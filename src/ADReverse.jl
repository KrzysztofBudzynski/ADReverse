module ADReverse

using LinearAlgebra
using Base: @get!

include("reversediff.jl")
include("Network.jl")

export NeuralNetwork, Dense, forward, backward!, sgd_update!, crossentropyloss, train,
       binary_crossentropy_loss, reset_gradients!, Value, sigmoid, relu, identity_activation, 
       sum_elems, square_elems, SSE_loss, Conv1D, MaxPool1D, Embedding, Recurrent, 
       Flatten, adam_update!

end
