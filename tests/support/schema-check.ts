// Checks a value against a schema of docs/openapi.yaml, for the tests that hold the node's real
// answers to its spec. It knows the part of JSON Schema the spec uses: `$ref`, `type` (one or a
// list), `properties` and `required`, `items`, `enum`, `const`, `oneOf`/`anyOf`/`allOf`, and
// `additionalProperties` given as a schema. Anything else in a schema is not checked.
// Resolves to the list of problems, each as `<path>: <what is wrong>`; empty when the value fits.

type Schema = Record<string, any>;

const typeOf = value => (value === null ? 'null' : Array.isArray(value) ? 'array' : Number.isInteger(value) ? 'integer' : typeof value);
const fits = (type, value) => type === typeOf(value) || (type === 'number' && typeof value === 'number');

export function schemaProblems(spec: Schema, schema: Schema, value: unknown, path = '$'): string[] {
  if (schema.$ref) return schemaProblems(spec, schema.$ref.slice(2).split('/').reduce((at, key) => at?.[key], spec), value, path);
  if (schema.allOf) return schema.allOf.flatMap(part => schemaProblems(spec, part, value, path));
  for (const choice of ['oneOf', 'anyOf']) {
    if (schema[choice] && !schema[choice].some(part => schemaProblems(spec, part, value, path).length === 0)) {
      return [`${path}: fits none of its ${choice} schemas`];
    }
  }
  const types = [schema.type].flat().filter(Boolean);
  if (types.length && !types.some(type => fits(type, value))) return [`${path}: is ${typeOf(value)}, not ${types.join(' or ')}`];
  if (schema.enum && !schema.enum.includes(value)) return [`${path}: ${JSON.stringify(value)} is not one of ${JSON.stringify(schema.enum)}`];
  if ('const' in schema && schema.const !== value) return [`${path}: is not ${JSON.stringify(schema.const)}`];
  const problems = [];
  if (typeOf(value) === 'object') {
    for (const key of schema.required ?? []) if (!Object.hasOwn(value as object, key)) problems.push(`${path}: lacks required ${key}`);
    for (const [key, field] of Object.entries(value as object)) {
      const fieldSchema = schema.properties?.[key] ?? (typeof schema.additionalProperties === 'object' ? schema.additionalProperties : null);
      if (fieldSchema) problems.push(...schemaProblems(spec, fieldSchema, field, `${path}.${key}`));
    }
  }
  if (Array.isArray(value) && schema.items) value.forEach((item, i) => problems.push(...schemaProblems(spec, schema.items, item, `${path}[${i}]`)));
  return problems;
}
