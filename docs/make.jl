using Documenter
using DocumenterInterLinks
using DynamicPPL
using AbstractPPL
using BridgeStan
# NOTE: This is necessary to ensure that if we print something from
# Distributions.jl in a doctest, then the shown value will not include
# a qualifier; that is, we don't want `Distributions.Normal{Float64}`
# but rather `Normal{Float64}`. The latter is what will then be printed
# in the doctest as run in `test/runtests.jl`, and so we need to stay
# consistent with that.
using Distributions
using DocumenterMermaid
using MCMCChains
using InferenceObjects
using MarginalLogDensities
using AbstractMCMC: AbstractMCMC
using Random

# Doctest setup
DocMeta.setdocmeta!(
    DynamicPPL, :DocTestSetup, :(using DynamicPPL, MCMCChains); recursive=true
)
# Need this to document a method which uses a type inside the extension
DPPLMLDExt = Base.get_extension(DynamicPPL, :DynamicPPLMarginalLogDensitiesExt)

links = InterLinks(
    "AbstractPPL" => "https://turinglang.org/AbstractPPL.jl/stable/",
    "Distributions" => "https://juliastats.org/Distributions.jl/stable/",
)

makedocs(;
    sitename="DynamicPPL",
    # The API index.html page is fairly large, and violates the default HTML page size
    # threshold of 200KiB, so we double that.
    format=Documenter.HTML(;
        size_threshold=2^10 * 400, mathengine=Documenter.HTMLWriter.MathJax3()
    ),
    modules=[
        DynamicPPL,
        Base.get_extension(DynamicPPL, :DynamicPPLBridgeStanExt),
        Base.get_extension(DynamicPPL, :DynamicPPLMCMCChainsExt),
        Base.get_extension(DynamicPPL, :DynamicPPLInferenceObjectsExt),
        Base.get_extension(DynamicPPL, :DynamicPPLMarginalLogDensitiesExt),
    ],
    pages=[
        "Home" => "index.md",
        "Contributor onboarding" => "onboarding.md",
        "Conditioning and fixing" => "conditionfix.md",
        "VarNamedTuple" => [
            "vnt/motivation.md",
            "vnt/design.md",
            "vnt/implementation.md",
            "vnt/arraylikeblocks.md",
            "vnt/manipulation.md",
        ],
        "Model evaluation" => "evaluation.md",
        "Tilde-statements" => "tilde.md",
        "Initialisation strategies" => "init.md",
        "Transform strategies" => "transforms.md",
        "Fixed transforms" => "fixed_transforms.md",
        "Model composition" => "to_distribution_and_to_submodel.md",
        "Accumulators" => [
            "accs/overview.md",
            "accs/existing.md",
            "accs/threadsafe.md",
            "accs/values.md",
        ],
        "LogDensityFunction" => ["ldf/overview.md", "ldf/models.md", "ldf/subsampling.md"],
        "Migrating old VarInfo code" => "migration.md",
        "API" => "api.md",
    ],
    checkdocs=:exports,
    doctest=false,
    plugins=[links],
)
