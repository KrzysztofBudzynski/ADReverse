function pad_1d(x::Array{Float32,3}, padding::Int)
    padding == 0 && return x
    C, L, B = size(x)
    padded = zeros(Float32, C, L + 2*padding, B)
    padded[:, padding+1:end-padding, :] = x
    return padded
end

function unpad_1d(x::Array{Float32,3}, padding::Int)
    padding == 0 && return x
    return x[:, padding+1:end-padding, :]
end

mutable struct Conv1D <: AbstractLayer
    weights::Value{Matrix{Float32}}
    bias::Value{Matrix{Float32}}
    stride::Int
    padding::Int
    input::Value{Array{Float32,3}}
    output::Value{Array{Float32,3}}
    padded::Array{Float32,3}
    activation::Function
    X_buf::Matrix{Float32}
    dX_buf::Matrix{Float32}
    window_buf::Vector{Float32}
    weights_m::Matrix{Float32}
    weights_v::Matrix{Float32}
    bias_m::Matrix{Float32}
    bias_v::Matrix{Float32}
    t::Int64
end

function Conv1D(in_channels::Int, out_channels::Int, kernel_size::Int;
                activation::Function=relu, stride::Int=1, padding::Int=0, use_bias::Bool=true)
    scale = sqrt(2.0f0 / (in_channels * kernel_size))
    weight_data = Float32.(randn(out_channels, in_channels * kernel_size) * scale)
    bias_data = use_bias ? zeros(Float32, out_channels, 1) : zeros(Float32, 0, 0)

    weights = Value(weight_data)
    bias = Value(bias_data)

    input = Value(zeros(Float32, in_channels, 1, 1))
    output = Value(zeros(Float32, out_channels, 1, 1))

    weights_m = zeros(size(weight_data))
    weights_v = zeros(size(weight_data))
    bias_m = use_bias ? zeros(size(bias_data)) : zeros(Float32, 0, 0)
    bias_v = use_bias ? zeros(size(bias_data)) : zeros(Float32, 0, 0)

    padded = zeros(Float32, 0, 0, 0)
    X_buf = Matrix{Float32}(undef, 0, 0)
    dX_buf = Matrix{Float32}(undef, 0, 0)
    window_buf = Vector{Float32}(undef, 0)

    Conv1D(weights, bias, stride, padding, input, output,
           padded, activation, X_buf, dX_buf, window_buf,
           weights_m, weights_v, bias_m, bias_v, 0)
end

function forward(layer::Conv1D, x::Value{Array{Float32,3}})
    C_in, L_in, B = size(x.data)
    kernel_size = size(layer.weights.data, 2) ÷ C_in
    C_out = size(layer.weights.data, 1)
    padded = pad_1d(x.data, layer.padding)
    layer.padded = padded
    L_padded = size(padded, 2)
    L_out = div(L_padded - kernel_size, layer.stride) + 1
    out_data = zeros(Float32, C_out, L_out, B)

    if size(layer.X_buf, 1) != C_in * kernel_size || size(layer.X_buf, 2) != L_out
        layer.X_buf = Matrix{Float32}(undef, C_in * kernel_size, L_out)
    end

    if length(layer.window_buf) != C_in * kernel_size
        layer.window_buf = Vector{Float32}(undef, C_in * kernel_size)
    end

    for b in 1:B
        for i in 1:L_out
            start_idx = (i-1) * layer.stride + 1
            end_idx = start_idx + kernel_size - 1
            window = @view padded[:, start_idx:end_idx, b]
            copyto!(layer.window_buf, vec(window))
            layer.X_buf[:, i] = layer.window_buf
        end
        mul!(view(out_data, :, :, b), layer.weights.data, layer.X_buf)
    end

    if !isempty(layer.bias.data)
        for b in 1:B
            for i in 1:L_out
                @views out_data[:, i, b] .+= layer.bias.data
            end
        end
    end

    out = Value(out_data, "conv1d")
    out._prev = Set([layer.weights, layer.bias, x])
    padded_grad = zeros(Float32, size(padded))
    weights_grad = zeros(Float32, size(layer.weights.data))
    bias_grad = !isempty(layer.bias.data) ? zeros(Float32, size(layer.bias.data)) : zeros(Float32, 0, 0)

    if size(layer.dX_buf, 1) != C_in * kernel_size || size(layer.dX_buf, 2) != L_out
        layer.dX_buf = Matrix{Float32}(undef, C_in * kernel_size, L_out)
    end

    out._backward = function()
        fill!(padded_grad, 0)
        fill!(weights_grad, 0)
        !isempty(bias_grad) && fill!(bias_grad, 0)

        for b in 1:B
            grad_out = @view out.grad[:, :, b]
            mul!(layer.dX_buf, transpose(layer.weights.data), grad_out)
            mul!(weights_grad, grad_out, transpose(layer.X_buf), 1.0, 1.0)

            if !isempty(bias_grad)
                sum!(view(bias_grad, :, 1), grad_out)
            end

            for i in 1:L_out
                start_idx = (i-1) * layer.stride + 1
                end_idx = start_idx + kernel_size - 1
                window_grad = reshape(view(layer.dX_buf, :, i), C_in, kernel_size)
                @views padded_grad[:, start_idx:end_idx, b] .+= window_grad
            end
        end

        x_grad = unpad_1d(padded_grad, layer.padding)
        x.grad .+= x_grad
        layer.weights.grad .+= weights_grad

        if !isempty(layer.bias.data)
            layer.bias.grad .+= bias_grad
        end
    end

    layer.input = x
    layer.output = out
    return layer.activation(out)
end

function reset_gradients!(layer::Conv1D)
    layer.weights.grad .= 0
    layer.bias.grad .= 0
end

function sgd_update!(layer::Conv1D, batch_size::Int64, eps::Real)
    layer.weights.data .-= layer.weights.grad * eps
    layer.bias.data .-= layer.bias.grad * eps
    reset_gradients!(layer)
end

function adam_update!(layer::Conv1D, ε::Real, β1, β2, δ)
    layer.t += 1
    ε = Float32(ε)

    update_param!(layer.weights, layer.weights_m, layer.weights_v, layer.t, ε, β1, β2, δ)

    if !isempty(layer.bias.data)
        update_param!(layer.bias, layer.bias_m, layer.bias_v, layer.t, ε, β1, β2, δ)
    end
end
