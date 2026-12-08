mutable struct Flatten <: AbstractLayer
    input::Value{Array{Float32, 3}}
    output::Value{Matrix{Float32}}
    original_dims::Tuple
end

Flatten() = Flatten(
    Value(zeros(Float32, 0, 0, 0)),
    Value(zeros(Float32, 0, 0)),
    ()
)

function forward(layer::Flatten, x::Value{<:AbstractArray})
    dims = size(x.data)
    nd = ndims(x.data)
    
    if nd < 2
        error("Flatten layer requires at least 2D input")
    end
    
    layer.original_dims = dims
    features = prod(dims[1:end-1])
    batch_size = dims[end]
    flattened_data = reshape(x.data, features, batch_size)
    out = Value(flattened_data, "flatten")
    out._prev = Set([x])
    
    out._backward = function()
        x_grad = reshape(out.grad, layer.original_dims)
        x.grad .+= x_grad
    end
    
    layer.input = x
    layer.output = out
    return out
end

function reset_gradients!(layer::Flatten)
end

function sgd_update!(layer::Flatten, batch_size::Int, ε::Real)
end

function adam_update!(layer::Flatten, a::Real, b::Real, c::Real, d::Real)
end
