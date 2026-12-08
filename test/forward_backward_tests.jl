using ADReverse
using LinearAlgebra
using Test

function test_dense_forward_single()
    layer = Dense(2, 3, identity)
    layer.weights.data .= Float32[1.0 2.0; 3.0 4.0; 5.0 6.0]
    layer.bias.data .= Float32[0.1, 0.2, 0.3]
    x = Value(reshape(Float32[0.5, -0.5], (2, 1)))
    output = forward(layer, x)
    expected = Float32[
        1.0 * 0.5 + 2.0 * (-0.5) + 0.1,
        3.0 * 0.5 + 4.0 * (-0.5) + 0.2,
        5.0 * 0.5 + 6.0 * (-0.5) + 0.3
    ]
    @test output.data ≈ reshape(expected, (3, 1))
end

function test_dense_backward_single()
    layer = Dense(2, 3, identity)
    layer.weights.data .= Float32[1.0 2.0; 3.0 4.0; 5.0 6.0]
    layer.bias.data .= Float32[0.1, 0.2, 0.3]
    x = Value(reshape(Float32[0.5, -0.5], (2, 1)))
    z = forward(layer, x)
    z.grad .= reshape(Float32[1.0, -1.0, 0.5], (3, 1))
    backward!(z)
    expected_dw = Float32[0.5 -0.5; 0.5 -0.5; 0.5 -0.5]
    expected_db = Float32[1.0, 1.0, 1.0]
    expected_dx = Float32[9, 12]
    @test layer.weights.grad ≈ expected_dw
    @test layer.bias.grad ≈ expected_db
    @test x.grad ≈ reshape(expected_dx, (2, 1))
end

function run_single_sample_tests()
    @testset "Dense Layer (Single Sample)" begin
        test_dense_forward_single()
        test_dense_backward_single()
    end
end

run_single_sample_tests()
