/**
 * Schema-tolerant renderer for configuration fields that the UI does not know
 * explicitly: primitives are editable, objects / arrays are shown read-only.
 * Keeps the frontend working if the backend adds settings.
 */
import { titleCase } from "../lib/format";
import { Field, NumberInput, Toggle } from "./ui";

export function extraKeys(obj: Record<string, unknown>, known: readonly string[]): string[] {
  return Object.keys(obj)
    .filter((k) => !known.includes(k))
    .sort();
}

export function ExtraFields({
  obj,
  known,
  onChange,
  idPrefix,
}: {
  obj: Record<string, unknown>;
  known: readonly string[];
  onChange: (key: string, value: unknown) => void;
  idPrefix: string;
}) {
  const keys = extraKeys(obj, known);
  if (!keys.length) return null;
  return (
    <div className="flex flex-col gap-2 border-t border-line pt-2 mt-1">
      <span className="label">Additional backend settings</span>
      <div className="grid grid-cols-2 gap-2">
        {keys.map((k) => {
          const v = obj[k];
          const id = `${idPrefix}-${k}`;
          if (typeof v === "boolean") {
            return <Toggle key={k} id={id} checked={v} onChange={(b) => onChange(k, b)} label={titleCase(k)} />;
          }
          if (typeof v === "number") {
            return (
              <Field key={k} label={titleCase(k)} htmlFor={id}>
                <NumberInput id={id} value={v} onChange={(n) => onChange(k, n ?? 0)} />
              </Field>
            );
          }
          if (typeof v === "string" || v === null) {
            return (
              <Field key={k} label={titleCase(k)} htmlFor={id}>
                <input id={id} value={v ?? ""} onChange={(e) => onChange(k, e.target.value === "" && v === null ? null : e.target.value)} />
              </Field>
            );
          }
          return (
            <Field key={k} label={`${titleCase(k)} (read-only)`}>
              <code className="text-[11px] text-fg-dim break-all">{JSON.stringify(v)}</code>
            </Field>
          );
        })}
      </div>
    </div>
  );
}
