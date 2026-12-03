"""
LSTM model.  (c) 2021 Georgia Tech

Copyright 2021, Georgia Institute of Technology (Georgia Tech)
Atlanta, Georgia 30332
All Rights Reserved

Template code for CS 7643 Deep Learning

Georgia Tech asserts copyright ownership of this template and all derivative
works, including solutions to the projects assigned in this course. Students
and other users of this template code are advised not to share it with others
or to make it available on publicly viewable websites including repositories
such as Github, Bitbucket, and Gitlab.  This copyright statement should
not be removed or edited.

Sharing solutions with current or future students of CS 7643 Deep Learning is
prohibited and subject to being investigated as a GT honor code violation.

-----do not edit anything above this line---
"""

import numpy as np
import torch
import torch.nn as nn


class LSTM(nn.Module):
    # You will need to complete the class init function, and forward function

    def __init__(self, input_size, hidden_size):
        """ Init function for LSTM class
            Args:
                input_size (int): the number of features in the inputs.
                hidden_size (int): the size of the hidden layer
            Returns: 
                None
        """
        super(LSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        ################################################################################
        # TODO:                                                                        #
        #   Declare LSTM weights and attributes in order specified below to pass GS.   #
        #   You should include weights and biases regarding using nn.Parameter:        #
        #       1) i_t: input gate                                                     #
        #       2) f_t: forget gate                                                    #
        #       3) g_t: cell gate, or the tilded cell state                            #
        #       4) o_t: output gate                                                    #
        #   for each equation above, initialize the weights,biases for input prior     #
        #   to weights, biases for hidden.                                             #
        #   when initializing the weights consider that in forward method you          #
        #   should NOT transpose the weights.                                          #
        #   You also need to include correct activation functions                      #
        ################################################################################

        # i_t: input gate
        self.W_ai = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.b_ai = nn.Parameter(torch.Tensor(hidden_size))
        self.W_bi = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_bi = nn.Parameter(torch.Tensor(hidden_size))

        # f_t: the forget gate
        self.W_af = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.b_af = nn.Parameter(torch.Tensor(hidden_size))
        self.W_bf = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_bf = nn.Parameter(torch.Tensor(hidden_size))

        # g_t: the cell gate
        self.W_ag = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.b_ag = nn.Parameter(torch.Tensor(hidden_size))
        self.W_bg = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_bg = nn.Parameter(torch.Tensor(hidden_size))

        # o_t: the output gate
        self.W_ao = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.b_ao = nn.Parameter(torch.Tensor(hidden_size))
        self.W_bo = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_bo = nn.Parameter(torch.Tensor(hidden_size))
        
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

        ################################################################################
        #                              END OF YOUR CODE                                #
        ################################################################################
        self.init_hidden()

    def init_hidden(self):
        for p in self.parameters():
            if p.data.ndimension() >= 2:
                nn.init.xavier_uniform_(p.data)
            else:
                nn.init.zeros_(p.data)

    def forward(self, x: torch.Tensor):
        """Assumes x is of shape (batch, sequence, feature)"""

        ################################################################################
        # TODO:                                                                        #
        #   Implement the forward pass of LSTM. Please refer to the equations in the   #
        #   corresponding section of jupyter notebook. Iterate through all the time    #
        #   steps and return only the hidden and cell state, h_t and c_t.              #
        #   h_t and c_t should be initialized to zeros.                                #
        #   Note that this time you are also iterating over all of the time steps.     #
        ################################################################################
        batch_size, seq_len, _ = x.shape
        h_t = torch.zeros(batch_size, self.hidden_size, device=x.device )
        c_t = torch.zeros(batch_size, self.hidden_size, device=x.device )
        
        for t in range(seq_len):
            x_t = x[:, t, :]
            i_t = self.sigmoid(torch.matmul(x_t,self.W_ai) + self.b_ai + torch.matmul(h_t,self.W_bi) + self.b_bi)
            f_t = self.sigmoid(torch.matmul(x_t,self.W_af) + self.b_af + torch.matmul(h_t,self.W_bf) + self.b_bf)
            g_t = self.tanh(torch.matmul(x_t,self.W_ag) + self.b_ag + torch.matmul(h_t,self.W_bg) + self.b_bg)
            o_t = self.sigmoid(torch.matmul(x_t,self.W_ao) + self.b_ao + torch.matmul(h_t,self.W_bo) + self.b_bo)
            
            c_t = f_t * c_t + i_t * g_t
            h_t = o_t * self.tanh(c_t)
        
        
        ################################################################################
        #                              END OF YOUR CODE                                #
        ################################################################################
        return (h_t, c_t)
