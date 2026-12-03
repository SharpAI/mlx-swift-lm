import MLX
import MLXLMCommon
import MLXNN

/// SharpAI's ``SwitchLinear`` starts with zero weights, so a randomly built MoE
/// model has silent experts. Tests that compare expert outputs fill them first.
/// Modules are visited in name order so that a seed reproduces the weights.
func fillExpertWeights(_ module: Module) {
    for (_, child) in module.namedModules().sorted(by: { $0.0 < $1.0 }) {
        guard let experts = child as? SwitchLinear else { continue }
        let shape = experts.weight.shape
        let scale = 1 / Float(shape[shape.count - 1]).squareRoot()
        let weight = MLXRandom.uniform(low: -scale, high: scale, shape)
            .asType(experts.weight.dtype)
        experts.update(parameters: ModuleParameters.unflattened(["weight": weight]))
    }
}
