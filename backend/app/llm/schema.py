"""Turn a Pydantic model into a JSON schema that every Bedrock tool spec accepts."""

from typing import Any

from pydantic import BaseModel


def tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    """`model_json_schema()` with `$ref`s inlined and `title`s dropped.

    Some Bedrock models reject `$ref`/`$defs`. The titles are noise that costs input tokens.
    Recursive models aren't supported (none of our output schemas are recursive).
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})
    return _inline(schema, defs, seen=())


def _inline(node: Any, defs: dict[str, Any], seen: tuple[str, ...]) -> Any:
    if isinstance(node, list):
        return [_inline(item, defs, seen) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        if name in seen:
            raise ValueError(f"recursive schema ({name}) can't be inlined")
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        return _inline({**defs[name], **siblings}, defs, (*seen, name))
    return {
        key: (
            # `properties` maps field names to schemas: a field may itself be called "title".
            {name: _inline(sub, defs, seen) for name, sub in value.items()}
            if key == "properties"
            else _inline(value, defs, seen)
        )
        for key, value in node.items()
        if key != "title"
    }
