# [Existing accumulators in DynamicPPL](@id existing-accumulators)

DynamicPPL provides a number of built-in accumulators which can be used as-is; they cover many of the typical use-cases for accumulators.

## Log-probability accumulators

```@docs
LogPriorAccumulator
LogLikelihoodAccumulator
LogJacobianAccumulator
LogJointInternalAccumulator
```

There are various convenience functions in DynamicPPL to combine the outputs from these accumulators:

```@docs; canonical=false
getlogjoint
getlogjoint_internal
getlogprior
getlogprior_internal
getloglikelihood
getlogjac
```

## Storing values

```@docs
RawValueAccumulator
VectorValueAccumulator
VectorParamAccumulator
```

and their associated convenience functions:

```@docs
get_raw_values
get_parameter_values
get_colon_eq_values
get_vector_values
get_vector_params
```

## Miscellaneous

```@docs
PriorDistributionAccumulator
get_priors
FixedTransformAccumulator
get_fixed_transforms
```
