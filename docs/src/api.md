# API

The docstrings of the exported names, of the operator `div` (a method of `Base.div`) and of the metric remeshing `adapt`
(a method of `SimplexAdapt.adapt`), followed by those of the documented internals.

## Exported

```@autodocs
Modules = [MicroFE]
Private = false
```

```@docs
Base.div(::Any)
```

```@autodocs
Modules = [MicroFESimplexAdaptExt]
```

## Internals

```@autodocs
Modules = [MicroFE]
Public = false
Filter = t -> t !== div
```
