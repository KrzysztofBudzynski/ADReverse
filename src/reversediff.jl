mutable struct Value{T}
    data::T
    grad::T
    _backward::Function
    _prev::Set{Value}
    _op::String
end

function Value(data::T, op::String = "") where {T}
    Value(
        data,
        zero(data),
        () -> nothing,
        Set{Value}(),
        op
    )
end

function Base.:+(a::Value{T}, b::Value{T}) where {T}
    out_data = a.data + b.data
    out = Value(out_data, "+")
    out._prev = Set([a, b])

    out._backward = function()
        if a.grad isa AbstractArray
            a.grad .+= out.grad
        else
            a.grad += out.grad
        end

        if b.grad isa AbstractArray
            b.grad .+= out.grad
        else
            b.grad += out.grad
        end
    end

    return out
end

function Base.:-(a::Value{T}, b::Value{T}) where T
    out_data = a.data - b.data
    out = Value(out_data, "-")
    out._prev = Set([a, b])

    out._backward = function()
        if a.grad isa AbstractArray
            a.grad .+= out.grad
        else
            a.grad += out.grad
        end

        if b.grad isa AbstractArray
            b.grad .-= out.grad
        else
            b.grad -= out.grad
        end
    end

    return out
end

function Base.:-(a::Value{T}, b::AbstractArray) where T
    b_val = Value(b, "const")
    return a - b_val
end

function Base.:*(a::Value{T}, b::Value{T}) where {T}
    out_data = a.data * b.data
    out = Value(out_data, "*")
    out._prev = Set([a, b])

    out._backward = function()
        if a.grad isa AbstractArray
            a.grad .+= b.data .* out.grad
        else
            a.grad += b.data * out.grad
        end

        if b.grad isa AbstractArray
            b.grad .+= a.data .* out.grad
        else
            b.grad += a.data * out.grad
        end
    end

    return out
end

function sigmoid(a::Value{T}) where T
    s = 1 ./ (1 .+ exp.(-a.data))
    out = Value(s, "sigmoid")
    out._prev = Set([a])
    out._backward = () -> a.grad .+= out.grad .* (s .* (1 .- s))
    return out
end

function relu(a::Value{T}) where T
    mask = a.data .> 0
    rel = a.data .* mask
    out = Value(rel, "relu")
    out._prev = Set([a])
    out._backward = () -> a.grad .+= out.grad .* mask
    return out
end

function sum_elems(a::Value{T}) where {T<:AbstractArray}
    total = sum(a.data)
    out = Value(total, "sum")
    out._prev = Set([a])
    out._backward = () -> a.grad .+= fill(out.grad, size(a.data))
    return out
end

function square_elems(a::Value{T}) where {T<:AbstractArray}
    sq = a.data .^ 2
    out = Value(sq, "square")
    out._prev = Set([a])
    out._backward = () -> a.grad .+= 2 .* a.data .* out.grad
    return out
end

function show_graph(v::Value; indent=0)
    println(" "^indent * "Value(data=$(v.data), grad=$(v.grad), op=$(v._op)")
    for child in v._prev
        show_graph(child; indent=indent+2)
    end
end

function SSE_loss(output::Value{<:AbstractArray}, target::AbstractArray)
    diff = output - Value(target, "target")
    sq = square_elems(diff)
    return sum_elems(sq)
end

function binary_crossentropy_loss(output::Value{T}, target::AbstractArray) where {T<:AbstractArray}
    ε = 1e-7
    target = Float32.(target)
    
    clipped = clamp.(output.data, ε, 1 - ε)
    loss_val = -sum(target .* log.(clipped) .+ (1 .- target) .* log.(1 .- clipped))

    loss = Value(loss_val, "binary_crossentropy")
    loss._prev = Set([output])
    loss._backward = () -> begin
        dLdp = (clipped .- target) ./ (clipped .* (1 .- clipped))
        output.grad .+= dLdp .* loss.grad
    end
    return loss
end

function identity_activation(x::Value{T}) where {T}
    out = Value(copy(x.data), "identity")
    out._prev = Set([x])
    out._backward = () -> (x.grad .+= out.grad)
    return out
end

function crossentropyloss(logits::Value{<:AbstractArray}, target::AbstractArray)
    probs = softmax(logits.data; dims=1)
    loss_val = -sum(Float32.(target) .* log.(probs .+ 1e-9)) / size(logits.data, 2)
    out = Value(loss_val, "crossentropy")
    out._prev = Set([logits])
    out._backward = () -> begin
        dLdp = (probs .- Float32.(target)) / size(logits.data, 2)
        logits.grad .+= dLdp .* out.grad
    end
    return out
end

function backward!(v::Value)
    visited = IdSet{Value}()
    topo = Value[]

    function build_topo(node::Value)
        if node ∉ visited
            push!(visited, node)
            for child in node._prev
                build_topo(child)
            end
            push!(topo, node)
        end
    end

    build_topo(v)

    for node in topo
        if node.grad isa AbstractArray
            fill!(node.grad, zero(eltype(node.grad)))
        else
            node.grad = zero(node.grad)
        end
    end

    if v.grad isa AbstractArray
        fill!(v.grad, one(eltype(v.grad)))
    else
        v.grad = one(v.grad)
    end

    for node in reverse(topo)
        node._backward()
    end
end
