"""
Utility functions for model training.
"""

import random
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureDataset(torch.utils.data.Dataset):
    
    def __init__(
        self, 
        instance_information: dict[str, dict[str, Any]],
        iterations: Optional[int] = None,
        feature_dropout_prob: float = 0.0,
        maximum_features: Optional[int] = None,
    ) -> None:
        """
        Initializes dataset instance to load feature vectors.

        Args:
            instance_information:  Dictionary with information about the instance (i.e., specimen or section)
            label_mapping:  Dictionary with label names as keys and indices for one-hot encoding as values.
            iterations:  Number of iterations for training.
            feature_dropout_prob:  Probability for randomly dropping out a feature.
            maximum_features:  Maximum number of features. If more features are available, 
                randomly select a subset equal to the maximum.
            repetitions:  Number of times each case is sampled if no fixed length is used.
        """
        # define instance attributes
        self.instance_information = instance_information
        self.feature_names = list(self.instance_information.keys())
        self.iterations = iterations
        self.feature_dropout_prob = feature_dropout_prob
        self.maximum_features = maximum_features

    def __len__(self) -> int:
        if self.iterations is None:
            return len(self.feature_names)
        else:
            return self.iterations

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
        """
        Load one or more sets of features for the instance.

        Args:
            index:  Index for selecting features from the dataset.

        Returns:
            specimen_index:  Index of specimen in the dataset.
            features:  Concatenated feature vectors.
            positions:  Contatenated position vectors corresponding 
                to the feature vectors.
            label:  Specimen label.
            weight:  Instance weight for balancing loss contribution.
        """
        # get the instance
        instance_name = self.feature_names[index % len(self.feature_names)]
        # get instance information
        instance = self.instance_information[instance_name]

        # create clinical feature vector
        clinical_features = torch.tensor([[
            instance['age'] / 100,
            float(instance['sex'] == 'M'),
            float(instance['location_group'] == "head"), 
            float(instance['location_group'] == "neck"), 
            float(instance['location_group'] == "trunk"), 
            float(instance['location_group'] == "extremity"), 
            float(instance['location_group'] == "hand-foot"), 
            float(instance['location_group'] == "handpalm-footsole"), 
        ]])

        features = []
        positions = []
        section_offset = 0
        # load feature dictionary
        for feature_name in instance['filenames']:
            feature_dict = torch.load(Path(instance['directory'])/feature_name) 
            features.append(feature_dict['features'])
            slide_positions = torch.tensor(feature_dict['positions'])
            # offset the section indices to make them unique across the slides of the instance
            if len(slide_positions):
                slide_positions[:, 0] += section_offset
                section_offset = int(slide_positions[:, 0].max()) + 1
            positions.append(slide_positions)

        # concatenate features
        features = torch.concatenate(features, dim=0)
        positions = torch.concatenate(positions, dim=0)
        
        # convert label to tensor
        label = torch.tensor(instance['label']).to(torch.float32)

        # get features and randomly drop out features
        if self.feature_dropout_prob > 0.0:
            # create the selection mask
            selection_mask = torch.rand(features.shape[0]) > self.feature_dropout_prob 
            # include a random feature if none were selected
            if not selection_mask.any():
                selection_mask = [False]*features.shape[0]
                selection_mask[random.randint(0, len(selection_mask)-1)] = True

            # apply the selection mask
            features = features[selection_mask, :]
            positions = positions[selection_mask, :]

        # randomly select features up to the maximum number
        if self.maximum_features is not None and features.shape[0] > self.maximum_features:
            indices = list(range(features.shape[0]))
            random.shuffle(indices)
            features = features[indices[:self.maximum_features], :]
            positions = positions[indices[:self.maximum_features], :]

        # convert features and positions to torch tensors
        features = features.to(torch.float32)
        positions = positions.to(torch.float32)

        return instance_name, features, positions, clinical_features, label, instance['weight']


class CCELoss(nn.Module):

    def __init__(
        self,
        gamma: float = 0.0,
        aggregation='mean',
    ) -> None:
        """
        Initialize the cross-entropy loss.

        Args:
            gamma:  Parameter that governs the relative importance of incorrect 
                predictions. If gamma equals 0.0, the cross-entropy loss is equal to the 
                cross-entropy loss.
        """
        super().__init__()
        self.gamma = gamma
        if aggregation == 'mean':
            self.aggregation = torch.mean
        elif aggregation == 'sum':
            self.aggregation = torch.sum
        else:
            ValueError('Invalid aggregation function')

    def forward(self, logit: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """ 
        Args:
            logit:  Logit predictions volumes of shape: (batch, logit).
            y_true:  True label volumes of matching shape: (batch, prob).
        
        Returns:
            loss:  Cross-entropy loss averaged over all instances in the batch.
        """
        # check if the logit prediction and true labels are of equal shape
        if logit.shape != y_true.shape:
            raise ValueError('Shape of predicted and true labels do not match.')
        
        # check if the values of y_true range between 0.0-1.0
        if torch.min(y_true) < 0.0 or torch.max(y_true) > 1.0:
            raise ValueError('Invalid values for y_true (outside the range 0.0-1.0).')
        
        # calculate the cross-entropy
        log_y_pred = F.log_softmax(logit, dim=1)
        cross_entropy = -(log_y_pred * y_true)
        instance_loss = self.aggregation(cross_entropy, dim=-1)

        # compute the mean loss over the batch
        loss = torch.mean(instance_loss)

        return loss


class BCELoss(nn.Module):

    def __init__(
        self,
        gamma: float = 0.0,
        aggregation='mean',
    ) -> None:
        """
        Initialize the cross-entropy loss.

        Args:
            gamma:  Parameter that governs the relative importance of incorrect 
                predictions. If gamma equals 0.0, the cross-entropy loss is equal to the 
                cross-entropy loss.
        """
        super().__init__()
        self.gamma = gamma
        if aggregation == 'mean':
            self.aggregation = torch.mean
        elif aggregation == 'sum':
            self.aggregation = torch.sum
        else:
            ValueError('Invalid aggregation function')

    def forward(self, logit: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """ 
        Args:
            logit:  Logit predictions volumes of shape: (batch, logit).
            y_true:  True label volumes of matching shape: (batch, prob).
        
        Returns:
            loss:  Cross-entropy loss averaged over all instances in the batch.
        """
        # check if the logit prediction and true labels are of equal shape
        if logit.shape != y_true.shape:
            raise ValueError('Shape of predicted and true labels do not match.')
        
        # check if the values of y_true range between 0.0-1.0
        if torch.min(y_true) < 0.0 or torch.max(y_true) > 1.0:
            raise ValueError('Invalid values for y_true (outside the range 0.0-1.0).')
        
        # calculate the cross-entropy        
        binary_cross_entropy = -(y_true*torch.log(torch.sigmoid(logit)) 
                                 + (1-y_true)*torch.log(1-torch.sigmoid(logit)))
        instance_loss = self.aggregation(binary_cross_entropy, dim=-1)

        # compute the mean loss over the batch
        loss = torch.mean(instance_loss)

        return loss
    

class MSELoss(nn.Module):

    def __init__(self, aggregation='mean') -> None:
        super().__init__()
        if aggregation == 'mean':
            self.aggregation = torch.mean
        elif aggregation == 'sum':
            self.aggregation = torch.sum
        else:
            ValueError('Invalid aggregation function')

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """ 
        Args:
            y_pred:  Predictions volumes of shape: (batch, class, X, Y, ...).
            y_true:  True label volumes of matching shape: (batch, class, X, Y, ...).
        
        Returns:
            loss:  MSE loss averaged over all images in the batch.
        """
        # check if the prediction and true labels are of equal shape
        if y_pred.shape != y_true.shape:
            raise ValueError('Shape of predicted and true labels do not match.')
                
        # flatten the images and labels (but keep the dimension of the batch and channels)
        y_true_flat = y_true.contiguous().view(*y_true.shape[0:2], -1)
        y_pred_flat = y_pred.contiguous().view(*y_pred.shape[0:2], -1)

        # calculate the mean squared error
        MSE = self.aggregation((y_true_flat-y_pred_flat)**2, dim=-1)

        # compute the mean loss over the batch
        instance_loss = torch.sum(MSE, dim=1)
        loss = torch.mean(instance_loss)

        return loss