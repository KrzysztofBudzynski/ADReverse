using ADReverse
using Test

function test_dense_layer()
    println("Testing Dense layer...")
    
    layer = Dense(100, 10, relu)
    x = Value(randn(Float32, 100, 32))
    
    y = forward(layer, x)
    @assert size(y.data) == (10, 32) "Dense layer output size mismatch"
    
    println("  ✓ Dense layer passed")
end

function test_conv1d_layer()
    println("Testing Conv1D layer...")

    layer = Conv1D(16, 32, 3; padding=1, stride=1)
    x = Value(randn(Float32, 16, 100, 64))
    
    y = forward(layer, x)
    @assert size(y.data) == (32, 100, 64) "Conv1D output size mismatch with padding"
    
    layer2 = Conv1D(16, 32, 3; padding=0, stride=2)
    y2 = forward(layer2, x)
    expected_length = div(100 - 3, 2) + 1
    @assert size(y2.data) == (32, expected_length, 64) "Conv1D output size mismatch without padding"
    
    println("  ✓ Conv1D layer passed")
end

function test_maxpool1d_layer()
    println("Testing MaxPool1D layer...")
    
    layer = MaxPool1D(2; stride=2, padding=0)
    x = Value(randn(Float32, 8, 100, 32))
    
    y = forward(layer, x)
    @assert size(y.data) == (8, 50, 32) "MaxPool1D output size mismatch"
    
    layer2 = MaxPool1D(3; stride=1, padding=1)
    y2 = forward(layer2, x)
    @assert size(y2.data) == (8, 100, 32) "MaxPool1D with padding output size mismatch"
    
    println("  ✓ MaxPool1D layer passed")
end

function test_flatten_layer()
    println("Testing Flatten layer...")
    
    layer = Flatten()
    
    x3d = Value(randn(Float32, 4, 5, 6))
    y3d = forward(layer, x3d)
    @assert size(y3d.data) == (4*5, 6) "Flatten 3D input failed"
    
    println("  ✓ Flatten layer passed")
end

function test_embedding_layer()
    println("Testing Embedding layer...")
    
    vocab_size = 1000
    embedding_dim = 50
    layer = Embedding(vocab_size, embedding_dim)
    
    x = Value(rand(1:vocab_size, 20, 16) .|> Float32)
    
    y = forward(layer, x)
    @assert size(y.data) == (embedding_dim, 20, 16) "Embedding layer output size mismatch"
    
    println("  ✓ Embedding layer passed")
end

function test_all_layers()
    println("Starting layer dimension tests...")
    println("="^50)
    
    test_dense_layer()
    test_conv1d_layer()
    test_maxpool1d_layer()
    test_flatten_layer()
    test_embedding_layer()
    
    println("="^50)
    println("All layer dimension tests passed successfully!")
end

test_all_layers()
