"""Validation - schema enforcement for tool call arguments and done() payloads.

Provides:
  - FieldSpec: description of one field in a schema
  - OutputSchema: collection of FieldSpecs with strict/non-strict mode
  - ValidationResult: outcome of a validation check (valid, errors, warnings)
  - validate_args: validate a dict against an OutputSchema
  - ValidatingToolRegistry: BaseToolRegistry subclass that validates before dispatch
  - DoneValidator: Protocol for done-payload validators
  - SimpleDoneValidator: validates that required fields are present in done()
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

from looplet.tools import BaseToolRegistry, ToolSpec, _summarize_args_dict
from looplet.types import ErrorKind, ToolCall, ToolContext, ToolError, ToolResult

if TYPE_CHECKING:
    from looplet.tools import _PreparedToolCall

logger = logging.getLogger(__name__)

# Map field_type string to Python types for isinstance checks
_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "int": int,
    "float": (float, int),  # int is a valid float
    "bool": bool,
    "list": list,
    "dict": dict,
}


# ── FieldSpec ────────────────────────────────────────────────────────


@dataclass
class FieldSpec:
    """Description of one field in an OutputSchema.

    Args:
        name: Field name (must match the arg key).
        field_type: A type tag, Python type, or tuple of accepted Python types.
        required: Whether the field must be present.
        description: Human-readable description for documentation.
        allowed_values: Restrict to a fixed set of values (enum-like).
    """

    name: str
    field_type: str | type | tuple[type, ...]
    required: bool = True
    description: str = ""
    allowed_values: list[Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.field_type, (type, tuple)):
            return
        if self.field_type != "any" and self.field_type not in _TYPE_MAP:
            raise ValueError(f"unsupported field type: {self.field_type!r}")


# ── OutputSchema ─────────────────────────────────────────────────────


@dataclass
class OutputSchema:
    """Collection of FieldSpecs describing expected tool call arguments.

    Args:
        fields: Mapping of field_name -> FieldSpec.
        strict: If True, unknown fields are errors rather than warnings.
    """

    fields: dict[str, FieldSpec]
    strict: bool = False


_SCHEMA_TYPES = {kind.__name__: kind for kind in (str, int, float, bool, list, dict, type(None))}


def _schema_to_payload(schema: OutputSchema | Literal["parameters"]) -> dict[str, Any]:
    if schema == "parameters":
        return {"source": "parameters"}
    fields = {}
    for name, spec in schema.fields.items():
        accepted = spec.field_type
        if isinstance(accepted, str):
            accepted = _TYPE_MAP.get(accepted) if accepted != "any" else None
        if accepted is None:
            names = None
        else:
            kinds = accepted if isinstance(accepted, tuple) else (accepted,)
            if any(kind not in _SCHEMA_TYPES.values() for kind in kinds):
                raise ValueError(f"field {name!r} uses unsupported Python types: {kinds!r}")
            names = [kind.__name__ for kind in kinds]
        fields[name] = {
            "types": names,
            "required": spec.required,
            "description": spec.description,
            "allowed_values": spec.allowed_values,
        }
    payload = {"strict": schema.strict, "fields": fields}
    encoded = json.loads(json.dumps(payload, allow_nan=False))
    if encoded != payload:
        raise ValueError("argument validation contains values that change during JSON encoding")
    _schema_from_payload(encoded)
    return encoded


def _schema_from_payload(payload: Any) -> OutputSchema | Literal["parameters"]:
    if payload == {"source": "parameters"}:
        return "parameters"
    if not isinstance(payload, dict) or set(payload) != {"strict", "fields"}:
        raise ValueError("argument_validation needs exactly 'strict' and 'fields'")
    if type(payload["strict"]) is not bool or not isinstance(payload["fields"], dict):
        raise ValueError("argument_validation needs a boolean 'strict' and a fields mapping")
    fields = {}
    for name, entry in payload["fields"].items():
        expected = {"types", "required", "description", "allowed_values"}
        if not isinstance(name, str) or not isinstance(entry, dict) or set(entry) != expected:
            raise ValueError(f"invalid argument_validation field: {name!r}")
        names = entry["types"]
        if names is not None and (
            not isinstance(names, list)
            or any(not isinstance(kind, str) or kind not in _SCHEMA_TYPES for kind in names)
        ):
            raise ValueError(f"field {name!r} has unsupported validation types: {names!r}")
        if type(entry["required"]) is not bool or not isinstance(entry["description"], str):
            raise ValueError(
                f"field {name!r} needs a boolean required flag and a description string"
            )
        allowed = entry["allowed_values"]
        if allowed is not None and not isinstance(allowed, list):
            raise ValueError(f"field {name!r} allowed_values must be a list or null")
        fields[name] = FieldSpec(
            name=name,
            field_type="any" if names is None else tuple(_SCHEMA_TYPES[kind] for kind in names),
            required=entry["required"],
            description=entry["description"],
            allowed_values=allowed,
        )
    json.dumps(payload, allow_nan=False)
    return OutputSchema(fields=fields, strict=payload["strict"])


# ── ValidationResult ─────────────────────────────────────────────────


@dataclass
class ValidationResult:
    """Outcome of a validation check.

    Args:
        valid: True if all required constraints passed.
        errors: List of hard constraint violations.
        warnings: List of soft advisories (e.g. unknown fields).
    """

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── validate_args ─────────────────────────────────────────────────────


def validate_args(schema: OutputSchema, args: dict[str, Any]) -> ValidationResult:
    """Validate a dict of tool call arguments against an OutputSchema.

    Checks:
    1. Required fields are present.
    2. Field types match (basic isinstance).
    3. allowed_values constraint respected.
    4. Unknown fields: warning (non-strict) or error (strict).

    Returns a ValidationResult with all discovered issues.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # Check required fields and types
    for name, spec in schema.fields.items():
        if name not in args:
            if spec.required:
                errors.append(f"missing required field: {name!r}")
            continue

        value = args[name]

        # Type check (skip for 'any')
        if spec.field_type != "any":
            expected = (
                spec.field_type
                if isinstance(spec.field_type, (type, tuple))
                else _TYPE_MAP.get(spec.field_type)
            )
            if expected is not None:
                expected_types = expected if isinstance(expected, tuple) else (expected,)
                wrong_bool = (
                    isinstance(value, bool) and int in expected_types and bool not in expected_types
                )
                if wrong_bool or not isinstance(value, expected):
                    expected_name = " or ".join(kind.__name__ for kind in expected_types)
                    errors.append(
                        f"field {name!r}: expected {expected_name}, got {type(value).__name__}"
                    )

        # allowed_values check
        if spec.allowed_values is not None and not any(
            isinstance(value, bool) == isinstance(allowed, bool) and value == allowed
            for allowed in spec.allowed_values
        ):
            errors.append(
                f"field {name!r}: value {value!r} not in allowed values {spec.allowed_values}"
            )

    # Unknown fields
    known = set(schema.fields.keys())
    unknown = set(args.keys()) - known
    for unk in sorted(unknown):
        if schema.strict:
            errors.append(f"unknown field: {unk!r}")
        else:
            warnings.append(f"unknown field: {unk!r}")

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


# ── ValidatingToolRegistry ────────────────────────────────────────────


class ValidatingToolRegistry(BaseToolRegistry):
    """BaseToolRegistry subclass that validates args against a schema before dispatch.

    Tools registered with register_with_schema() have their args validated
    before execution. Invalid args produce a ToolResult with an error message.
    Tools registered normally (via _register()) bypass validation.
    """

    def __init__(self, *, retain_results: bool = True) -> None:
        super().__init__(retain_results=retain_results)
        self._schemas: dict[str, OutputSchema | Literal["parameters"]] = {}

    @property
    def schemas(self) -> dict[str, OutputSchema | Literal["parameters"]]:
        """Snapshot of registered argument validation schemas."""
        return dict(self._schemas)

    def _new_empty_clone(self) -> ValidatingToolRegistry:
        return ValidatingToolRegistry(retain_results=self._retain_results)

    def clone(
        self,
        *,
        include: Collection[str] | None = None,
        exclude: Collection[str] = (),
        resources: Mapping[str, Any] | None = None,
        deep_copy_parameters: bool = False,
    ) -> ValidatingToolRegistry:
        cloned = cast(
            ValidatingToolRegistry,
            super().clone(
                include=include,
                exclude=exclude,
                resources=resources,
                deep_copy_parameters=deep_copy_parameters,
            ),
        )
        for name, spec in cloned.tool_specs.items():
            if name in self._schemas:
                schema = self._schemas[name]
                cloned._schemas[name] = copy.deepcopy(schema) if deep_copy_parameters else schema
        return cloned

    def register_with_schema(self, spec: Any, schema: OutputSchema) -> None:
        """Register a ToolSpec with an accompanying validation schema."""
        self.register(spec)
        self._schemas[spec.name] = schema

    def register_typed(self, spec: Any) -> None:
        """Validate top-level JSON types and enums from a tool's parameter schema."""
        self.register(spec)
        self._schemas[spec.name] = "parameters"

    def replace(self, spec: ToolSpec) -> ToolSpec | None:
        """Replace ``spec`` and clear any stale explicit schema for that name."""
        previous = super().replace(spec)
        self._schemas.pop(spec.name, None)
        return previous

    def unregister(self, name: str) -> ToolSpec:
        """Remove ``name`` along with any registered validation schema."""
        removed = super().unregister(name)
        self._schemas.pop(name, None)
        return removed

    def clear(self) -> None:
        """Clear all registered tools and validation schemas."""
        super().clear()
        self._schemas.clear()

    def sync_origin(
        self,
        origin: str,
        specs: Sequence[ToolSpec],
        *,
        protected: Collection[str] = (),
        allow_override_origins: Collection[str | None] = (),
        resources: Mapping[str, Any] | None = None,
        argument_schemas: Mapping[str, OutputSchema | Literal["parameters"]] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Synchronize ``origin`` tools and keep validation schemas aligned."""
        validated_schemas: dict[str, OutputSchema | Literal["parameters"]] = {}
        if argument_schemas is not None:
            if not isinstance(argument_schemas, Mapping):
                raise TypeError("argument_schemas must be a mapping or None")
            for spec in specs:
                if spec.name in argument_schemas:
                    schema = argument_schemas[spec.name]
                    if schema != "parameters" and not isinstance(schema, OutputSchema):
                        raise TypeError(
                            f"argument_schemas[{spec.name!r}] must be OutputSchema or 'parameters'"
                        )
                    validated_schemas[spec.name] = schema
        summary = super().sync_origin(
            origin,
            specs,
            protected=protected,
            allow_override_origins=allow_override_origins,
            resources=resources,
        )
        for name, schema in validated_schemas.items():
            self._schemas[name] = schema
        return summary

    @staticmethod
    def _typed_schema(parameter_schema: dict[str, Any]) -> OutputSchema:
        required = set(parameter_schema.get("required", []))
        type_map: dict[str, tuple[type, ...]] = {
            "string": (str,),
            "integer": (int,),
            "number": (float, int),
            "boolean": (bool,),
            "array": (list,),
            "object": (dict,),
            "null": (type(None),),
        }
        fields = {}
        for name, parameter in parameter_schema.get("properties", {}).items():
            declared = parameter.get("type")
            declared_types = declared if isinstance(declared, list) else [declared]
            python_types = tuple(
                dict.fromkeys(
                    kind
                    for declared_type in declared_types
                    for kind in type_map.get(declared_type, ())
                )
            )
            fields[name] = FieldSpec(
                name=name,
                field_type=python_types or "any",
                required=name in required,
                allowed_values=parameter.get("enum"),
            )
        return OutputSchema(fields=fields)

    @property
    def _base(self) -> BaseToolRegistry:
        """Compatibility access to the registry that owns execution and results."""
        return self

    def _prepare_dispatch(
        self, call: ToolCall, *, ctx: ToolContext | None
    ) -> _PreparedToolCall | ToolResult:
        """Apply optional schemas once before the shared execution contract."""
        clean_args = {k: v for k, v in call.args.items() if not k.startswith("__")}
        parameter_schema = None
        if call.tool in self._schemas:
            schema = self._schemas[call.tool]
            if schema == "parameters":
                parameter_schema = self._tools[call.tool].to_json_schema()
                schema = self._typed_schema(parameter_schema)
            result = validate_args(schema, clean_args)
            if not result.valid:
                error_msg = "Validation failed: " + "; ".join(result.errors)
                return ToolResult(
                    tool=call.tool,
                    args_summary=_summarize_args_dict(clean_args),
                    data=None,
                    error=error_msg,
                    error_detail=ToolError(
                        kind=ErrorKind.VALIDATION, message=error_msg, retriable=False
                    ),
                    call_id=call.call_id,
                )
        return super()._prepare_dispatch(call, ctx=ctx, _parameter_schema=parameter_schema)


# ── DoneValidator Protocol ────────────────────────────────────────────


@runtime_checkable
class DoneValidator(Protocol):
    """Protocol for done-payload validators.

    Implementations check that the agent's final done() call payload
    contains all required fields and meets any domain-specific constraints.
    """

    def validate_done(self, payload: dict[str, Any]) -> ValidationResult: ...


# ── SimpleDoneValidator ───────────────────────────────────────────────


class SimpleDoneValidator:
    """Validates that required_fields are present in the done() payload.

    Optional fields are accepted without warnings. Any other fields
    in the payload produce a warning.
    """

    def __init__(
        self,
        required_fields: list[str],
        optional_fields: list[str] | None = None,
    ) -> None:
        self.required_fields = list(required_fields)
        self.optional_fields = list(optional_fields or [])

    def validate_done(self, payload: dict[str, Any]) -> ValidationResult:
        """Check that all required_fields are present; warn about unexpected fields."""
        errors: list[str] = []
        warnings: list[str] = []

        for fname in self.required_fields:
            if fname not in payload:
                errors.append(f"missing required done field: {fname!r}")

        known = set(self.required_fields) | set(self.optional_fields)
        for key in sorted(payload.keys()):
            if key not in known:
                warnings.append(f"unexpected done field: {key!r}")

        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)
