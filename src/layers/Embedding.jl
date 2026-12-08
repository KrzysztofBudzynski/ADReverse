mutable struct Embedding <: AbstractLayer
    input_size::Int
    output_size::Int
    weights::Value{Matrix{Float32}}
    last_indices::Matrix{Int}
    output_buf::Array{Float32,3}
    grad_buf::Matrix{Float32}
    weights_m::Matrix{Float32}
    weights_v::Matrix{Float32}
    t::Int64
end

function Embedding(input_size::Int, output_size::Int)
    weight_data = Float32.(randn(output_size, input_size) * sqrt(2 / input_size))
    weights = Value(weight_data)
    weights_m = zeros(size(weight_data))
    weights_v = zeros(size(weight_data))

    return Embedding(
                     input_size,
                     output_size,
                     weights,
                     zeros(Int, 0, 0),
                     Array{Float32,3}(undef, 0, 0, 0),
                     zeros(Float32, 0, 0),
                     weights_m,
                     weights_v,
                     0
                    )
end

function forward(layer::Embedding, input::Value{Matrix{Float32}})
    vocab_idxs = ndims(input.data) == 1 ? 
    reshape(trunc.(Int, input.data), :, 1) :
    trunc.(Int, input.data)

    layer.last_indices = vocab_idxs
    seq_len, batch_size = size(vocab_idxs)
    output_size = layer.output_size
    input_size = layer.input_size

    if size(layer.output_buf) != (output_size, seq_len, batch_size)
        layer.output_buf = Array{Float32,3}(undef, output_size, seq_len, batch_size)
    end

    if size(layer.grad_buf) != (output_size, input_size)
        layer.grad_buf = zeros(Float32, output_size, input_size)
    end

    weights_data = layer.weights.data

    @inbounds for j in 1:batch_size
        for i in 1:seq_len
            idx = vocab_idxs[i, j]
            for k in 1:output_size
                layer.output_buf[k, i, j] = weights_data[k, idx]
            end
        end
    end

    out = Value(copy(layer.output_buf), "embedding")
    out._prev = Set([layer.weights, input])

    out._backward = function()
        grad_data = out.grad
        weights_grad = layer.weights.grad

        fill!(layer.grad_buf, 0)
        @inbounds for j in 1:batch_size
            for i in 1:seq_len
                idx = vocab_idxs[i, j]
                for k in 1:output_size
                    layer.grad_buf[k, idx] += grad_data[k, i, j]
                end
            end
        end
        weights_grad .+= layer.grad_buf
    end

    return out
end

function reset_gradients!(layer::Embedding)
    layer.weights.grad .= 0
end

function sgd_update!(layer::Embedding, batch_size::Int, ε::Real)
    ε = Float32(ε)
    unique_idxs = unique(layer.last_indices)
    for idx in unique_idxs
        layer.weights.data[:, idx] .-= ε .* layer.weights.grad[:, idx]
        layer.weights.grad[:, idx] .= 0
    end
end

function adam_update!(layer::Embedding, ε::Real, β1, β2, δ)
    layer.t += 1
    ε = Float32(ε)
    unique_idxs = unique(layer.last_indices)

    for idx in unique_idxs
        g = layer.weights.grad[:, idx]
        layer.weights_m[:, idx] .= β1 .* layer.weights_m[:, idx] .+ (1 - β1) .* g
        layer.weights_v[:, idx] .= β2 .* layer.weights_v[:, idx] .+ (1 - β2) .* (g .^ 2)
        m̂ = layer.weights_m[:, idx] ./ (1 - β1^layer.t)
        v̂ = layer.weights_v[:, idx] ./ (1 - β2^layer.t)
        layer.weights.data[:, idx] .-= ε .* m̂ ./ (sqrt.(v̂) .+ δ)
        layer.weights.grad[:, idx] .= 0
    end
end
