mutable struct Dense <: AbstractLayer
    weights::Value{Matrix{Float32}}
    bias::Value{Matrix{Float32}}
    input::Value{Matrix{Float32}}
    output::Value{Matrix{Float32}}
    activation::Function
    z::Value{Matrix{Float32}}
    weights_m::Matrix{Float32}
    weights_v::Matrix{Float32}
    bias_m::Matrix{Float32}
    bias_v::Matrix{Float32}
    t::Int64
end

function Dense(input_size::Int, output_size::Int, activation::Function=identity)
    weight_data = Float32.(randn(output_size, input_size) * sqrt(2 / input_size))
    bias_data = zeros(Float32, output_size, 1)
    
    weights = Value(weight_data)
    bias = Value(bias_data)
    input = Value(zeros(Float32, input_size, 1))
    output = Value(zeros(Float32, output_size, 1))
    z = Value(zeros(Float32, output_size, 1))

    weights_m = zeros(size(weight_data))
    weights_v = zeros(size(weight_data))
    bias_m = zeros(size(bias_data))
    bias_v = zeros(size(bias_data))

    Dense(weights, bias, input, output, activation, z,
          weights_m, weights_v, bias_m, bias_v, 0)
end

function forward(layer::Dense, x::Value{Matrix{Float32}})
    z_data = layer.weights.data * x.data .+ layer.bias.data
    layer.z.data = z_data
    layer.z.grad = zeros(Float32, size(z_data))
    layer.z._prev = Set([layer.weights, x, layer.bias])
    layer.z._backward = function()
        layer.weights.grad .+= layer.z.grad * x.data'
        if size(layer.bias.data) == (size(layer.z.grad, 1), 1)
            layer.bias.grad .+= sum(layer.z.grad, dims=2)
        else
            layer.bias.grad .+= layer.z.grad
        end
        x.grad .+= layer.weights.data' * layer.z.grad
    end
    
    a = layer.activation(layer.z)
    
    layer.input = x
    layer.output = a
    return a
end

function reset_gradients!(layer::Dense)
    layer.weights.grad .= 0
    layer.bias.grad .= 0
    layer.input.grad .= 0
    layer.output.grad .= 0
    layer.z.grad .= 0
end

function sgd_update!(layer::Dense, batch_size::Int, ε::Real)
    ε = Float32(ε)
    layer.weights.data .-= ε * layer.weights.grad
    layer.bias.data .-= ε * layer.bias.grad
    reset_gradients!(layer)
end

function adam_update!(layer::Dense, ε::Real, β1, β2, δ)
    layer.t += 1
    ε = Float32(ε)
    update_param!(layer.weights, layer.weights_m, layer.weights_v, layer.t, ε, β1, β2, δ)
    update_param!(layer.bias, layer.bias_m, layer.bias_v, layer.t, ε, β1, β2, δ)
end
