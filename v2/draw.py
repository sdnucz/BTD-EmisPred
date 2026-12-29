def draw_parameters(trial,space):
    params={}
    for name,spec in space.items():
        if not isinstance(spec,dict):
            params[name]=spec
        elif spec.get('kind')=='int':
            params[name]=trial.suggest_int(name,spec['low'],spec['high'],
                                          step=spec.get('step',1),log=spec.get('log',False))
        elif spec.get('kind')=='float':
            params[name]=trial.suggest_float(name,spec['low'],spec['high'],
                                            step=spec.get('step'),log=spec.get('log',False))
        elif spec.get('kind')=='categorical':
            params[name]=trial.suggest_categorical(name,spec['choices'])
        else:
            raise ValueError(f'Unknown search specification for {name}.')
    return params

