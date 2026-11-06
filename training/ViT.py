# Copyright (c) Facebook, Inc. and its affiliates.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Pytorch implementation of Vision Transformer (ViT)

Based on the timm library by Ross Wightman:
https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
"""

import math
import random
import warnings
from functools import partial
from typing import Callable, Optional, Union

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        *args,
        **kwargs,
    ) -> None:
        """
        Initialize multi-head self-attention layer.

        Args:
            embed_dim:  Dimensionality of embedding used throughout the model.
            num_heads:  Number of heads in each multi-head attention sub-layer.
            qkv_bias:  Indicates whether biases are added to the queries, keys, 
                and values.
            attn_drop:  Probablity of dropout for multi-head attention.
            proj_drop:  Probablity of dropout for fully-connected layer.
        """
        super().__init__()
        # initialize instance attributes
        self.num_heads = num_heads
        self.scale = (embed_dim // num_heads)**-0.5
        
        # initialize layers
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply multi-head self-attention.

        Args:
            x:  Input embeddings of shape (batch, tokens, embed_dim).
            pos:  Positions of the tokens (unused, kept for a consistent interface
                with RelPosMultiHeadAttention).
            attn_mask:  Optional additive attention mask that is added to the
                attention logits before the softmax.

        Returns:
            x:  Output embeddings of shape (batch, tokens, embed_dim).
            attn:  Attention matrix of shape (batch, heads, tokens, tokens).
        """
        B, N, C = x.shape
        # get the queries, keys, and values
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        # compute attention matrix
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # get attention weighted value embeddings and project them
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x, attn
    

class RelPosMultiHeadAttention(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        max_distance: int,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        n_prefix_tokens: int = 1,
    ) -> None:
        """
        Initialize multi-head self-attention layer.

        Args:
            embed_dim:  Dimensionality of embedding used throughout the model.
            num_heads:  Number of heads in each multi-head attention sub-layer.
            max_distance:  Maximum distance for relative positional embeddings.
            qkv_bias:  Indicates whether biases are added to the queries, keys, 
                and values.
            attn_drop:  Probablity of dropout for multi-head attention.
            proj_drop:  Probablity of dropout for fully-connected layer.
            n_prefix_tokens:  Number of tokens (e.g., [CLS] tokens) at the start 
                of the sequence that precede the tile tokens.
        """
        super().__init__()
        # initialize instance attributes
        self.num_heads = num_heads
        self.max_distance = max_distance
        self.n_prefix_tokens = n_prefix_tokens
        self.scale = (embed_dim // num_heads)**-0.5
        
        # initialize layers
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # initialize positional embeddings
        self.w_k_x = nn.Parameter(torch.zeros(((self.max_distance*2)+2, embed_dim // num_heads)))
        self.w_k_y = nn.Parameter(torch.zeros(((self.max_distance*2)+2, embed_dim // num_heads)))
        self.w_v_x = nn.Parameter(torch.zeros(((self.max_distance*2)+2, embed_dim // num_heads)))
        self.w_v_y = nn.Parameter(torch.zeros(((self.max_distance*2)+2, embed_dim // num_heads)))

        # initialize positional embedding parameters
        trunc_normal_(self.w_k_x, std=0.02)
        trunc_normal_(self.w_k_y, std=0.02)
        trunc_normal_(self.w_v_x, std=0.02)
        trunc_normal_(self.w_v_y, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply multi-head self-attention with 2D relative positional encodings.

        Relative x and y distances between tile tokens are clamped to the maximum
        distance and used to add learned relative position terms to both the
        attention logits (key side) and the attention output (value side). Tile
        tokens from different sections share a single learned 'special' embedding.
        The prefix tokens (e.g., [CLS] tokens) at the start of the sequence and
        any suffix tokens (e.g., clinical feature tokens) at the end of the 
        sequence receive no relative position contribution.

        Args:
            x:  Input embeddings of shape (batch, tokens, embed_dim), ordered as
                prefix tokens, tile tokens, and (optionally) suffix tokens.
            pos:  Positions of the tile tokens of shape (batch, tiles, 3),
                with the section index, x-position, and y-position.
            attn_mask:  Optional additive attention mask that is added to the
                attention logits before the softmax.

        Returns:
            x:  Output embeddings of shape (batch, tokens, embed_dim).
            attn:  Attention matrix of shape (batch, heads, tokens, tokens).
        """
        # create index matrices for indexing the relative positional encodings
        I_s = pos[..., 0].unsqueeze(-1) == pos[..., 0].unsqueeze(-2)
        I_x = pos[..., 1].unsqueeze(-1) - pos[..., 1].unsqueeze(-2)
        I_y = pos[..., 2].unsqueeze(-1) - pos[..., 2].unsqueeze(-2)

        # clamp to limit the distance
        I_x = torch.clamp(I_x, -self.max_distance, self.max_distance)
        I_y = torch.clamp(I_y, -self.max_distance, self.max_distance)

        # combine section mask with x and y distances
        special_idx = 2 * self.max_distance + 1
        I_x = torch.where(I_s, I_x + self.max_distance, special_idx).long()
        I_y = torch.where(I_s, I_y + self.max_distance, special_idx).long()

        # get the queries, keys, and values
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        H = self.num_heads

        # get the number of prefix, tile, and suffix tokens
        P = self.n_prefix_tokens
        S = pos.shape[1]
        F = N - P - S
        if F < 0:
            raise ValueError(
                f'The sequence length ({N}) is smaller than the number of prefix '
                f'tokens ({P}) plus the number of tile positions ({S}).'
            )

        # broadcast the index matrices across attention heads (views only,
        # this does not allocate new memory)
        idx_x = I_x.unsqueeze(1).expand(B, H, -1, -1)
        idx_y = I_y.unsqueeze(1).expand(B, H, -1, -1)

        # compute the query-key relative position bias by gathering from the
        # small (B, H, N, V) score tables (V = 2*max_distance+2 entries)
        # instead of materializing a (B, S, S, head_dim) embedding tensor,
        # which is prohibitively large for long sequences
        scores_k_x = torch.einsum("bhid,vd->bhiv", q, self.w_k_x)
        scores_k_y = torch.einsum("bhid,vd->bhiv", q, self.w_k_y)
        attn_relative = (
            torch.gather(scores_k_x[:, :, P:P+S, :], dim=-1, index=idx_x)
            + torch.gather(scores_k_y[:, :, P:P+S, :], dim=-1, index=idx_y)
        )
        # add zero relative-position rows/columns for prefix and suffix token interactions
        attn_relative = torch.nn.functional.pad(
            attn_relative,
            pad=(P, F, P, F),
            mode="constant",
            value=0,
        )

        # compute attention matrix
        attn_content = q @ k.transpose(-2, -1)
        attn = (attn_content + attn_relative) * self.scale
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # compute the value-side relative position contribution similarly:
        # aggregate attention weights per relative-position bucket
        # before multiplying by the (small) value embedding tables
        attn_sub = attn[:, :, P:P+S, P:P+S]
        bucket_v_x = attn_sub.new_zeros(B, H, S, self.w_v_x.shape[0])
        bucket_v_x.scatter_add_(-1, idx_x, attn_sub)
        bucket_v_y = attn_sub.new_zeros(B, H, S, self.w_v_y.shape[0])
        bucket_v_y.scatter_add_(-1, idx_y, attn_sub)
        out_relative = (
            torch.einsum("bhiv,vd->bhid", bucket_v_x, self.w_v_x)
            + torch.einsum("bhiv,vd->bhid", bucket_v_y, self.w_v_y)
        )
        # add zero relative-position rows for prefix and suffix token queries
        out_relative = torch.nn.functional.pad(
            out_relative,
            pad=(0, 0, P, F),
            mode="constant",
            value=0,
        )

        # get attention weighted value embeddings and project them
        out_content = attn @ v
        x = out_content + out_relative

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x, attn
        

def _no_grad_trunc_normal_(tensor: torch.Tensor, mean: float, std: float, 
                           a: float, b: float) -> torch.Tensor:
    """
    Fill a tensor in-place with values from a truncated normal distribution,
    without tracking gradients.

    Args:
        tensor:  Tensor to fill.
        mean:  Mean of the normal distribution.
        std:  Standard deviation of the normal distribution.
        a:  Minimum cutoff value.
        b:  Maximum cutoff value.

    Returns:
        tensor:  Filled tensor.
    """
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )
    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, 
                  a: float = -2.0, b: float = 2.0) -> torch.Tensor:
    # type: (torch.Tensor, float, float, float, float) -> torch.Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class MLP(nn.Module):
   
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        act_layer: torch.nn,
        dropout_prob: float,
    ) -> None:
        """
        Initialize multi-layer perceptron (MLP) for Transformer block.

        Args:
            in_features:  Dimensionality of input feature vector.
            hidden_features:  Dimensionality of hidden feature vector.
            out_features:  Dimensionality of output feature vector.
            act_layer:  Activation layer type.
            dropout_prob:  Probablity of dropout for fully-connected layers.
        """
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(dropout_prob)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class LayerScale(nn.Module):
    def __init__(
            self,
            dim: int,
            init_values: float = 1e-5,
            inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class EncoderLayer(nn.Module):
    
    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        mlp_ratio: Union[int, float],
        dropout_prob: float,
        attn_dropout_prob: float,
        act_layer: torch.nn,
        norm_layer: torch.nn,
        init_values: Optional[float] = None,
        use_rel_pos_embed: bool = False,
        max_distance: int = 10,
        n_prefix_tokens: int = 1,
    ) -> None:
        """
        Initialize Transformer encoder block.

        Args:
            embed_dim:  Dimensionality of embedding used throughout the model.
            n_heads:  Number of heads in each multi-head attention sub-layer.
            mlp_ratio:  Ratio between hidden and input/output feature vector 
                length of MLP.
            dropout_prob:  Probablity of dropout for positional embedding and 
                fully-connected layers.
            attn_dropout_prob:  Probablity of dropout for multi-head attention.
            act_layer:  Activation layer type.
            norm_layer:  Normalization layer type.
            pos_embed_config:  Dictionary with positional embedding configuration. 
            pytorch_attn_imp:  Indicates whether the Pytorch multi-head 
                self-attention implementation is used.
            init_values:  Initialization values for layer scaling.
            use_rel_pos_embed:  Indicates whether relative positional embeddings are used.
            max_distance:  Maximum distance for relative positional embeddings.
            n_prefix_tokens:  Number of tokens (e.g., [CLS] tokens) at the start 
                of the sequence that precede the tile tokens.
        """
        super().__init__()

        MHA = RelPosMultiHeadAttention if use_rel_pos_embed else MultiHeadAttention

        # initialize first sublayer (multi-head attention)
        self.norm1 = norm_layer(embed_dim)
        self.attn = MHA(
            embed_dim=embed_dim,
            num_heads=n_heads,
            qkv_bias=True,
            max_distance=max_distance,
            attn_drop=attn_dropout_prob,
            proj_drop=0,
            n_prefix_tokens=n_prefix_tokens,
        )
        # initialize layer scaling
        if init_values:
            self.ls1 = LayerScale(embed_dim, init_values=init_values)  
        else:
            self.ls1 = nn.Identity()
        
        # initialize second sublayer (mlp)
        self.norm2 = norm_layer(embed_dim)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            out_features=embed_dim,
            act_layer=act_layer,
            dropout_prob=dropout_prob,
        )
        # initialize layer scaling
        if init_values:
            self.ls2 = LayerScale(embed_dim, init_values=init_values)  
        else:
            self.ls2 = nn.Identity()

    def forward(self,
        x: torch.Tensor,
        pos: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_self_attention: bool = False,
    ) -> torch.Tensor:
        y, attn = self.attn(self.norm1(x), pos, attn_mask=attn_mask)
        x = x + self.ls1(y)
        x = x + self.ls2(self.mlp(self.norm2(x)))

        if return_self_attention:
            return x, attn
        else:
            return x


class ViT(nn.Module):

    def __init__(
        self,
        patch_shape: Optional[Union[int, tuple[int, int]]],
        input_dim: int,
        embed_dim: int,
        n_classes: Optional[int],
        depth: int,
        n_heads: int,
        mlp_ratio: Union[int, float],
        dropout_prob: float = 0.0,
        attn_dropout_prob: float = 0.0,
        tile_dropout_prob: float = 0.0,
        act_layer: Callable = nn.GELU,
        norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6),
        init_values: Optional[float] = None,
        max_tiles: Optional[int] = None,
        use_rel_pos_embed: bool = False,
        external_features: Optional[int] = None,
        max_distance: int = 10,
        *args,
        **kwargs,
    ) -> None:
        """
        Implementation of Vision Transformer (ViT).

        Args:
            patch_shape:  Spatial size of patches (if None, an aggregation layer 
                is used instead of the patch embedding layer, i.e. Conv2d).
            input_dim:  Dimensionality of input embedding (for aggregation layers)
                or the number of input channels (for patch embedding layer).
            embed_dim:  Dimensionality of embedding used throughout the model.
            n_classes:  Number of classes for prediction (if None or <1, 
                no classification layer is used).
            depth:  Number of transformer encoder layers.
            n_heads:  Number of heads in each multi-head attention sub-layer.
            mlp_ratio:  Ratio between hidden and input/output feature vector 
                length of MLP.
            dropout_prob:  Probablity of dropout for positional embedding and 
                fully-connected layers.
            attn_dropout_prob:  Probablity of dropout for multi-head attention.
            tile_dropout_prob:  Probablity of dropout for tiles.
            act_layer:  Activation layer type.
            norm_layer:  Normalization layer type.
            init_values:  Initialization values for layer scaling.
            max_tiles:  Random tiles are dropped if the maximum number of tiles is exceeded.
            use_rel_pos_embed:  Indicates whether relative positional embeddings are used.
            max_distance:  Maximum distance for relative positional embeddings.
        """
        super().__init__()

        # initialize instance attributes
        self.patch_shape = patch_shape
        if isinstance(self.patch_shape, int):
            self.patch_shape = (self.patch_shape, self.patch_shape)            
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.n_classes = n_classes
        self.depth = depth
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.dropout_prob = dropout_prob
        self.attn_dropout_prob = attn_dropout_prob
        self.tile_dropout_prob = tile_dropout_prob
        self.act_layer = act_layer
        self.norm_layer = norm_layer
        self.init_values = init_values
        self.max_tiles = torch.inf if max_tiles is None else max_tiles
        self.use_rel_pos_embed = use_rel_pos_embed
        self.external_features = external_features
        self.max_distance = max_distance

        # initialize patch embedding layer or aggregation layers
        self.aggregation_layers = nn.Sequential(
            nn.Linear(self.input_dim, self.embed_dim), 
            self.act_layer(), 
            nn.Dropout(self.dropout_prob)
        )
        # initialize cls token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # initialize external feature embedding layer
        if not (self.external_features is None or self.external_features == 0):
            self.ext_feat_embedder = nn.Linear(self.external_features, self.embed_dim)

        # stochastic depth decay rule
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    embed_dim=self.embed_dim,
                    n_heads=self.n_heads,
                    mlp_ratio=self.mlp_ratio,
                    dropout_prob=self.dropout_prob,
                    attn_dropout_prob=self.attn_dropout_prob,
                    act_layer=self.act_layer,
                    norm_layer=self.norm_layer,
                    init_values=self.init_values,
                    use_rel_pos_embed=self.use_rel_pos_embed,
                    max_distance=self.max_distance,
                    n_prefix_tokens=1,
                )
                for _ in range(depth)
            ]
        )
        self.norm = self.norm_layer(self.embed_dim)

        # initialize classifier head
        if self.n_classes is None:
            self.classifier = nn.Identity()
        elif self.n_classes < 1:
            self.classifier = nn.Identity()
        else: # Custom classifier head
            self.classifier = nn.Linear(embed_dim, self.n_classes) 

        # initialize parameter values
        trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_parameters)

    def _init_parameters(self, layer: torch.nn) -> None:
        """
        Initialize parameter values for layers in ViT.

        Args:
            layer:  Neural network layer.
        """
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            trunc_normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.LayerNorm):
            nn.init.constant_(layer.weight, 1.0)
            nn.init.constant_(layer.bias, 0)

    def forward(
        self, 
        x: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        ext_feat: Optional[torch.Tensor] = None,
        return_cls: bool = False,
        return_last_self_attention: bool = False,
    ) -> torch.Tensor:
        """ 
        Implementation of forward pass.
        
        Args:
            x:  Batch of input images or embeddings as (batch, channels, height, width).
            pos:  Positions of elements in the sequence as (batch, sequence, position).
            return_cls:  Indicates whether the cls token is returned.
            return_last_self_attention:  Indicates whether the last self attention 
                values are returned.
        """
        # convert features vectors
        # [B, C, D_in] -> [B, C, D_out]
        x = self.aggregation_layers(x)
        # apply tile dropout
        # [B, S, D] -> [B, s, D]
        N_tiles = x.shape[1]
        if self.tile_dropout_prob > 0.0 or N_tiles > self.max_tiles:
            # get the number of tiles to include
            included_tiles = min(round((1-self.tile_dropout_prob)*N_tiles), self.max_tiles)
            # generate a dropout mask
            dropout_mask = [True]*included_tiles + [False]*(N_tiles-included_tiles)
            random.shuffle(dropout_mask)
            # apply dropout mask
            x = x[:, dropout_mask, :]
            if pos is not None:
                pos = pos[:, dropout_mask, :]
        # create and add the [CLS] token to the sequence of embeddings 
        # (one for each item in the batch)
        # [1, 1, D] -> [B, 1, D]
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        # [B, S, D] -> [B, 1+S, D]
        x = torch.cat((cls_token, x), dim=1)     
 
        # create an embedding for the external features of the same size
        # as the image features and add it to the sequence
        if not (self.external_features is None or self.external_features == 0):
            ext_feat = self.ext_feat_embedder(ext_feat)
            # [B, S, D] -> [B, 1+S, D]
            x = torch.cat((x, ext_feat), dim=1) 
            
        # feed embeddings to stacked transformer encoder layers
        for i, layer in enumerate(self.encoder_layers):
            # [B, 1+S(+1), D] -> [B, 1+S(+1), D]
            if return_last_self_attention and i == len(self.encoder_layers)-1:
                x, attn = layer(x, pos, return_self_attention=True)
            else:
                x = layer(x, pos)

        # [B, 1+S(+1), D] -> [B, 1+S(+1), D]
        x = self.norm(x)
        # get the [CLS] token
        # [B, 1+S(+1), D] -> [B, D]
        cls = x[:, 0, :]

        # (optionally) make the classification prediction 
        # [B, D] -> [B, n_classes]
        out = self.classifier(cls)

        # return the final embedding or classification prediction 
        # and optionally the last self-attention values
        output = {'pred': out}
        if return_cls:
            output['cls'] = cls
        if return_last_self_attention:
            output['attn'] = attn
        
        return output

    def __repr__(self) -> str:
        """ 
        Print the layers and the total number of parameters.
        """
        n_params = 0
        n_params_train = 0
        for param in self.parameters():
            n = param.numel()
            n_params += n
            if param.requires_grad:
                n_params_train += n
        message = (
            f"{super().__repr__()}\n\n"
            f"Total number of parameters: {n_params}\n"
            f"Total number of trainable parameters: {n_params_train}"
        )
        return message
    

class ViTAdapted(nn.Module):

    def __init__(
        self,
        patch_shape: Optional[Union[int, tuple[int, int]]],
        input_dim: int,
        embed_dim: int,
        n_classes: Optional[int],
        depth: int,
        n_heads: int,
        mlp_ratio: Union[int, float],
        dropout_prob: float = 0.0,
        attn_dropout_prob: float = 0.0,
        tile_dropout_prob: float = 0.0,
        act_layer: Callable = nn.GELU,
        norm_layer: Callable = partial(nn.LayerNorm, eps=1e-6),
        init_values: Optional[float] = None,
        max_tiles: Optional[int] = None,
        use_rel_pos_embed: bool = False,
        external_features: Optional[int] = None,
        max_distance: int = 10,
        use_attn_mask: bool = False,
        attn_mask_last_layer_only: bool = False,
        single_head_last_layer: bool = False,
        *args,
        **kwargs,
    ) -> None:
        """
        Implementation of Vision Transformer (ViT), adapted to have one CLS token per class.

        Args:
            patch_shape:  Spatial size of patches (if None, an aggregation layer
                is used instead of the patch embedding layer, i.e. Conv2d).
            input_dim:  Dimensionality of input embedding (for aggregation layers)
                or the number of input channels (for patch embedding layer).
            embed_dim:  Dimensionality of embedding used throughout the model.
            n_classes:  Number of classes for prediction (if None or <1,
                no classification layer is used).
            depth:  Number of transformer encoder layers.
            n_heads:  Number of heads in each multi-head attention sub-layer.
            mlp_ratio:  Ratio between hidden and input/output feature vector
                length of MLP.
            dropout_prob:  Probablity of dropout for positional embedding and
                fully-connected layers.
            attn_dropout_prob:  Probablity of dropout for multi-head attention.
            tile_dropout_prob:  Probablity of dropout for tiles.
            act_layer:  Activation layer type.
            norm_layer:  Normalization layer type.
            init_values:  Initialization values for layer scaling.
            max_tiles:  Random tiles are dropped if the maximum number of tiles is exceeded.
            use_rel_pos_embed:  Indicates whether relative positional embeddings are used.
            max_distance:  Maximum distance for relative positional embeddings.
            use_attn_mask:  Indicates whether an attention mask is applied that
                prevents the per-class CLS tokens from attending to each other.
            attn_mask_last_layer_only:  Indicates whether the attention mask is
                only applied at the last encoder layer (the layer from which the
                self-attention values can also be saved via
                `return_last_self_attention`), instead of at every layer.
            single_head_last_layer:  Indicates whether the last encoder layer
                (the layer from which the self-attention values can also be
                saved via `return_last_self_attention`) uses a single
                attention head instead of `n_heads`.
        """
        super().__init__()

        # initialize instance attributes
        self.patch_shape = patch_shape
        if isinstance(self.patch_shape, int):
            self.patch_shape = (self.patch_shape, self.patch_shape)            
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.n_classes = n_classes
        self.depth = depth
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.dropout_prob = dropout_prob
        self.attn_dropout_prob = attn_dropout_prob
        self.tile_dropout_prob = tile_dropout_prob
        self.act_layer = act_layer
        self.norm_layer = norm_layer
        self.init_values = init_values
        self.max_tiles = torch.inf if max_tiles is None else max_tiles
        self.use_rel_pos_embed = use_rel_pos_embed
        self.external_features = external_features
        self.max_distance = max_distance
        self.use_attn_mask = use_attn_mask
        self.attn_mask_last_layer_only = attn_mask_last_layer_only
        self.single_head_last_layer = single_head_last_layer

        # initialize patch embedding layer or aggregation layers
        self.aggregation_layers = nn.Sequential(
            nn.Linear(self.input_dim, self.embed_dim),
            self.act_layer(),
            nn.Dropout(self.dropout_prob)
        )
        # initialize cls tokens
        self.cls_tokens = nn.Parameter(torch.zeros(1, self.n_classes, self.embed_dim))

        # initialize external feature embedding layer
        if not (self.external_features is None or self.external_features == 0):
            self.ext_feat_embedder = nn.Linear(self.external_features, self.embed_dim)

        # stochastic depth decay rule
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    embed_dim=self.embed_dim,
                    n_heads=1 if (self.single_head_last_layer and i == depth - 1) else self.n_heads,
                    mlp_ratio=self.mlp_ratio,
                    dropout_prob=self.dropout_prob,
                    attn_dropout_prob=self.attn_dropout_prob,
                    act_layer=self.act_layer,
                    norm_layer=self.norm_layer,
                    init_values=self.init_values,
                    use_rel_pos_embed=self.use_rel_pos_embed,
                    max_distance=self.max_distance,
                    n_prefix_tokens=self.n_classes,
                )
                for i in range(depth)
            ]
        )
        self.norm = self.norm_layer(self.embed_dim)

        # initialize classifier head
        if self.n_classes is None:
            self.classifiers = [nn.Identity() for _ in range(self.n_classes)]
        elif self.n_classes < 1:
            self.classifiers = [nn.Identity() for _ in range(self.n_classes)]
        else: # Custom classifier head
            self.classifiers = nn.ModuleList([nn.Linear(embed_dim, 1) for _ in range(self.n_classes)])

        # initialize parameter values
        trunc_normal_(self.cls_tokens, std=0.02)
        self.apply(self._init_parameters)

    def _init_parameters(self, layer: torch.nn) -> None:
        """
        Initialize parameter values for layers in ViT.

        Args:
            layer:  Neural network layer.
        """
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            trunc_normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.LayerNorm):
            nn.init.constant_(layer.weight, 1.0)
            nn.init.constant_(layer.bias, 0)

    def _build_cls_attn_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Build an additive attention mask that prevents the per-class [CLS]
        tokens (the first `n_classes` positions of the sequence) from
        attending to each other, while leaving every other interaction
        (including a [CLS] token attending to itself) unmasked.

        Args:
            seq_len:  Length of the full input sequence (cls tokens + tiles
                (+ external features)).
            device:  Device on which the mask should be created.
        """
        mask = torch.zeros(seq_len, seq_len, device=device)
        cls_cross_mask = ~torch.eye(self.n_classes, dtype=torch.bool, device=device)
        mask[:self.n_classes, :self.n_classes].masked_fill_(cls_cross_mask, float('-inf'))
        return mask

    def forward(
        self,
        x: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        ext_feat: Optional[torch.Tensor] = None,
        return_cls: bool = False,
        return_last_self_attention: bool = False,
    ) -> torch.Tensor:
        """
        Implementation of forward pass.

        Args:
            x:  Batch of input images or embeddings as (batch, channels, height, width).
            pos:  Positions of elements in the sequence as (batch, sequence, position).
            return_cls:  Indicates whether the cls token is returned.
            return_last_self_attention:  Indicates whether the last self attention
                values are returned.
        """
        # convert features vectors
        # [B, C, D_in] -> [B, C, D_out]
        x = self.aggregation_layers(x)
        # apply tile dropout
        # [B, S, D] -> [B, s, D]
        N_tiles = x.shape[1]
        if self.tile_dropout_prob > 0.0 or N_tiles > self.max_tiles:
            # get the number of tiles to include
            included_tiles = min(round((1-self.tile_dropout_prob)*N_tiles), self.max_tiles)
            # generate a dropout mask
            dropout_mask = [True]*included_tiles + [False]*(N_tiles-included_tiles)
            random.shuffle(dropout_mask)
            # apply dropout mask
            x = x[:, dropout_mask, :]
            if pos is not None:
                pos = pos[:, dropout_mask, :]
        # create and add the [CLS] tokens to the sequence of embeddings
        # for each item in the batch
        # [1, C, D] -> [B, C, D]
        cls_tokens = self.cls_tokens.expand(x.shape[0], -1, -1)
        # [B, S, D] -> [B, C+S, D]
        x = torch.cat((cls_tokens, x), dim=1)

        # create an embedding for the external features of the same size
        # as the image features and add it to the sequence
        if not (self.external_features is None or self.external_features == 0):
            ext_feat = self.ext_feat_embedder(ext_feat)
            # [B, S, D] -> [B, S+F, D]
            x = torch.cat((x, ext_feat), dim=1)

        # (optionally) build an attention mask that prevents the [CLS]
        # tokens from attending to each other
        attn_mask = None
        if self.use_attn_mask:
            attn_mask = self._build_cls_attn_mask(x.shape[1], x.device)

        # feed embeddings to stacked transformer encoder layers
        for i, layer in enumerate(self.encoder_layers):
            is_last_layer = i == len(self.encoder_layers) - 1
            # (optionally) restrict the mask to only the last encoder layer
            layer_attn_mask = attn_mask if (is_last_layer or not self.attn_mask_last_layer_only) else None
            # [B, C+S(+F), D] -> [B, C+S(+F), D]
            if return_last_self_attention and is_last_layer:
                x, attn = layer(x, pos, attn_mask=layer_attn_mask, return_self_attention=True)
            else:
                x = layer(x, pos, attn_mask=layer_attn_mask)

        # [B, C+S(+F), D] -> [B, C+S(+F), D]
        x = self.norm(x)
        # get the [CLS] token
        # [B, C+S(+F), D] -> [B, D]
        cls = x[:, :self.n_classes, :]

        # (optionally) make the classification prediction 
        # [B, D] -> [B, n_classes]
        out = []
        for i in range(cls.shape[1]):
            out.append(self.classifiers[i](cls[:, i, :]))
        out = torch.concat(out, dim=1)

        # return the final embedding or classification prediction 
        # and optionally the last self-attention values
        output = {'pred': out}
        if return_cls:
            output['cls'] = cls
        if return_last_self_attention:
            output['attn'] = attn
        
        return output

    def __repr__(self) -> str:
        """ 
        Print the layers and the total number of parameters.
        """
        n_params = 0
        n_params_train = 0
        for param in self.parameters():
            n = param.numel()
            n_params += n
            if param.requires_grad:
                n_params_train += n
        message = (
            f"{super().__repr__()}\n\n"
            f"Total number of parameters: {n_params}\n"
            f"Total number of trainable parameters: {n_params_train}"
        )
        return message