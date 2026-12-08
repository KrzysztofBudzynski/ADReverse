mutable struct MaxPool1D <: AbstractLayer
    pool_size::Int
    stride::Int
    padding::Int
    input::Value{Array{Float32,3}}
    output::Value{Array{Float32,3}}
    max_indices::Array{Int,3}
    orig_input_size::Tuple{Int,Int,Int}
end

function MaxPool1D(pool_size::Int; stride=pool_size, padding=0)
    MaxPool1D(pool_size, stride, padding, 
              Value(zeros(Float32, 0, 0, 0)), 
              Value(zeros(Float32, 0, 0, 0)), 
              zeros(Int, 0, 0, 0),
              (0, 0, 0))
end

function forward(layer::MaxPool1D, x::Value{Array{Float32,3}})
    C, L_in, B = size(x.data)
    layer.orig_input_size = size(x.data)
    
    padded = pad_1d_3d(x.data, layer.padding)
    L_out = div(size(padded, 2) - layer.pool_size, layer.stride) + 1
    
    out_data = zeros(Float32, C, L_out, B)
    max_indices = zeros(Int, C, L_out, B)
    
    for b in 1:B
        padded_b = @view padded[:, :, b]
        
        for c in 1:C
            channel_data = @view padded_b[c, :]
            
            for i in 1:L_out
                start_idx = (i-1)*layer.stride + 1
                end_idx = start_idx + layer.pool_size - 1
                max_val = -Inf32
                max_rel_idx = 1
                for j in 1:layer.pool_size
                    idx = start_idx + j - 1
                    val = channel_data[idx]
                    if val > max_val
                        max_val = val
                        max_rel_idx = j
                    end
                end
                
                out_data[c, i, b] = max_val
                max_indices[c, i, b] = start_idx + max_rel_idx - 1
            end
        end
    end
    
    out = Value(out_data, "maxpool1d")
    out._prev = Set([x])
    
    out._backward = function()
        x_grad = zeros(Float32, layer.orig_input_size)
        
        for b in 1:B
            orig_size = (layer.orig_input_size[1], layer.orig_input_size[2])
            padding = layer.padding
            
            for c in 1:C
                for i in 1:L_out
                    padded_idx = max_indices[c, i, b]
                    orig_idx = padded_idx - padding
                    if 1 <= orig_idx <= orig_size[2]
                        x_grad[c, orig_idx, b] += out.grad[c, i, b]
                    end
                end
            end
        end
        
        x.grad .+= x_grad
    end
    
    layer.input = x
    layer.output = out
    layer.max_indices = max_indices
    return out
end

function pad_1d_3d(x::Array{Float32,3}, padding::Int)
    padding == 0 && return x
    C, L, B = size(x)
    padded = zeros(Float32, C, L + 2*padding, B)
    padded[:, padding+1:end-padding, :] = x
    return padded
end

function unpad_1d_3d(x::Array{Float32,3}, padding::Int)
    padding == 0 && return x
    return x[:, padding+1:end-padding, :]
end

function sgd_update!(layer::MaxPool1D, batch_size::Int, ε::Real)
end

function reset_gradients!(layer::MaxPool1D)
end

function adam_update!(layer::MaxPool1D, a::Real, b::Real, c::Real, d::Real)
end
