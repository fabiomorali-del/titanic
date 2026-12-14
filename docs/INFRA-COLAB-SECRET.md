# Incidente: `UnscopedSecretError` derrubando runs do Colab

Data: 2026-12-14. Impacto: 3 de 5 runs de validacao de FT perdidas (~3.1
unidades de computa, ~2h de parede).

## Sintoma

```
Failed: UnscopedSecretError: Hermes could not read this profile's
HERMES_COLAB_CLIENT_ID (an internal profile-scoping bug on the multiplexed
gateway, not your configuration).
```

A mensagem diz "not your configuration" -- mas a configuracao estava correta.
Verificado no processo:

```
env HERMES_COLAB_CLIENT_ID set: True
env HERMES_COLAB_CLIENT_SECRET set: True
```

## Causa raiz

`hermes-colab/__init__.py`, funcao `_secret()`:

```python
def _secret(name):
    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return os.environ.get(name)      # fallback SO' no ImportError
    try:
        return get_secret(name)
    except Exception:
        return None                      # <- UnscopedSecretError cai AQUI
```

O fallback para `os.environ` estava amarrado ao `ImportError`. Quando
`get_secret` **existe mas levanta** `UnscopedSecretError` (o gateway
multiplexado perde o escopo do perfil), a excecao e' engolida e a funcao
devolve `None`. O plugin entao reporta "could not read this profile's ..."
mesmo com as duas variaveis corretamente presentes no ambiente.

E' o mesmo padrao de bug da licao 195: **fallback no lugar errado**. Detectar
por `ImportError` cobre "o modulo nao existe", nao "o modulo falhou".

## Conserto

Inverter a ordem: ambiente primeiro, `secret_scope` como ultimo recurso.
O `.env` ja' foi carregado pelo processo, entao `os.environ` e' a fonte mais
confiavel e nao depende de escopo.

```python
def _secret(name):
    val = os.environ.get(name)
    if val:
        return val
    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return None
    try:
        return get_secret(name)
    except Exception:
        return None
```

## Estado

Aplicado em `~/.hermes/plugins/hermes-colab/__init__.py` e testado isolado:

```
HERMES_COLAB_CLIENT_ID -> OK
HERMES_COLAB_CLIENT_SECRET -> OK
variavel inexistente -> None
```

**NAO entra em vigor ate' o gateway recarregar** (PID 3324 tem o modulo antigo
em memoria). `hermes gateway restart` interrompe todas as sessoes de chat
ativas, entao foi deliberadamente adiado. Ate' la', o sintoma pode reaparecer
a cada ~30-50 min de run.
