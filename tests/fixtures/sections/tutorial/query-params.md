---
hide:
  - navigation
---

# Query Parameters { #query-parameters }

Function parameters that are not path parameters are query parameters.

{* ../../docs_src/query_params/tutorial001.py hl[9] *}

## Optional parameters { #optional-parameters }

Set their default to `None`:

```python
# This is a comment, not a heading
def read(q: str | None = None): ...
```

### Deep { #deep }

{* ../../docs_src/query_params/tutorial002.py *}

## No anchor here

Text.

## No anchor here

````markdown
```python
x = 1
```
# Not a heading inside a four-backtick fence
````
