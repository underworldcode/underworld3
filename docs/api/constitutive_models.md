# Constitutive Models

## Viscous Flow Models

### ViscousFlowModel

```{eval-rst}
.. autoclass:: underworld3.constitutive_models.ViscousFlowModel
```

## Diffusion Models

### DiffusionModel

```{eval-rst}
.. autoclass:: underworld3.constitutive_models.DiffusionModel
```

### TransverseIsotropicFlowModel

```{eval-rst}
.. autoclass:: underworld3.constitutive_models.TransverseIsotropicFlowModel
```

## Viscoelastic Models

### ViscoElasticPlasticFlowModel

```{eval-rst}
.. autoclass:: underworld3.constitutive_models.ViscoElasticPlasticFlowModel
```

## Yield-law regularisation

### Micromorphic

Set on a yielding model as ``cm.Parameters.plastic_regularisation``.

```{eval-rst}
.. autoclass:: underworld3.constitutive_models.Micromorphic
   :members: length, modulus, mask, chi, shift, coupled_field_request
```

## Darcy Flow

### DarcyFlowModel

```{eval-rst}
.. autoclass:: underworld3.constitutive_models.DarcyFlowModel
```

## Solid-Mechanics Laws

The laws of the elasticity solvers, written in strain, exported as
`uw.constitutive_models.solid`.

### LinearElastic

```{eval-rst}
.. autoclass:: underworld3._solid_laws.LinearElastic
```

### MaxwellViscoelastic

```{eval-rst}
.. autoclass:: underworld3._solid_laws.MaxwellViscoelastic
```

### PowerLawViscoelastic

```{eval-rst}
.. autoclass:: underworld3._solid_laws.PowerLawViscoelastic
```

```{eval-rst}
.. autoclass:: underworld3._solid_laws.PowerLawRatio
```

### ElastoPlastic

```{eval-rst}
.. autoclass:: underworld3._solid_laws.ElastoPlastic
```

```{eval-rst}
.. autoclass:: underworld3._solid_laws.IsPositive
```
