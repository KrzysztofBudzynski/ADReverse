abstract type AbstractLayer end

include("Adam.jl")
include("layers/Dense.jl")
include("layers/Conv1D.jl")
include("layers/MaxPool1D.jl")
include("layers/Embedding.jl")
include("layers/Flatten.jl")

struct NeuralNetwork
    layers::Vector{AbstractLayer}
end

function forward(net::NeuralNetwork, x::Value{<:AbstractArray})
    for layer in net.layers
        x = forward(layer, x)
    end
    return x
end

function sgd_update!(net::NeuralNetwork, batch_size::Int, ε::Real)
    for layer in net.layers
        sgd_update!(layer, batch_size, ε)
    end
end

function adam_update!(net::NeuralNetwork, ε::Real, β1=0.9, β2=0.999, δ=1e-8)
    for layer in net.layers
        adam_update!(layer, ε, β1, β2, δ)
    end
end

function reset_gradients!(net::NeuralNetwork)
    for layer in net.layers
        reset_gradients!(layer)
    end
end

function train(net::NeuralNetwork, X_train::Matrix, y_train::Vector, X_test::Matrix, y_test::Vector;
               epochs::Int=5, batch_size::Int=1, lr::Float32=0.01f0,
               loss_function::Function=binary_crossentropy_loss,
               print_every::Int=1)

    n_train = size(X_train, 2)
    n_test = size(X_test, 2)

    function evaluate(X, y)
        n = size(X, 2)
        total_loss = 0.0f0
        total_acc = 0.0f0
        for i in 1:n
            x = hcat(X[:, i])
            y_true = hcat(y[i])
            x_val = Value(x, "input")
            output = forward(net, x_val)

            pred = output.data[1] >= 0.5f0 ? 1.0f0 : 0.0f0
            total_acc += (pred == y_true[1])

            L = loss_function(output, y_true)
            total_loss += L.data
        end
        return (loss = total_loss / n, acc = total_acc / n)
    end

    for epoch in 1:epochs
        total_train_loss = 0.0f0
        total_train_acc = 0.0f0

        t = @elapsed begin
            for batch_start in 1:batch_size:n_train
                batch_end = min(batch_start + batch_size - 1, n_train)
                batch_indices = batch_start:batch_end
                batch_size_actual = length(batch_indices)
                reset_gradients!(net)

                batch_loss = 0.0f0
                batch_acc = 0.0f0

                for i in batch_indices
                    x = hcat(X_train[:, i])
                    y_true = hcat(y_train[i])
                    x_val = Value(x, "input")
                    output = forward(net, x_val)
                    pred = output.data[1] >= 0.5f0 ? 1.0f0 : 0.0f0
                    batch_acc += (pred == y_true[1])
                    L = loss_function(output, y_true)
                    batch_loss += L.data
                    backward!(L)
                end

                sgd_update!(net, 1, lr)

                total_train_loss += batch_loss
                total_train_acc += batch_acc
            end
        end

        train_loss = total_train_loss / n_train
        train_acc = total_train_acc / n_train
        test_metrics = evaluate(X_test, y_test)

        if epoch % print_every == 0
            println("Epoch: $epoch")
            println("  Time: $(round(t, digits=2))s")
            println("  Train loss: $(round(train_loss, digits=4))")
            println("  Train acc:  $(round(train_acc, digits=4))")
            println("  Test loss:  $(round(test_metrics.loss, digits=4))")
            println("  Test acc:   $(round(test_metrics.acc, digits=4))\n")
        end
    end
end
