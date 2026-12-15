/** Minimal fixed-row-height virtualised list (renders only visible rows + overscan). */
import { useEffect, useRef, useState, type ReactNode } from "react";

/** Visible index window for a scroll position. Pure (unit tested). */
export function visibleRange(scrollTop: number, viewport: number, rowHeight: number, count: number, overscan = 8): [number, number] {
  if (count <= 0) return [0, 0];
  const first = Math.max(0, Math.floor(scrollTop / rowHeight) - overscan);
  const last = Math.min(count, Math.ceil((scrollTop + viewport) / rowHeight) + overscan);
  return [first, last];
}

export function VirtualList<T>({
  items,
  rowHeight,
  height,
  renderRow,
  header,
  ariaLabel,
  stickToEnd = false,
}: {
  items: T[];
  rowHeight: number;
  height: number;
  renderRow: (item: T, index: number) => ReactNode;
  header?: ReactNode;
  ariaLabel: string;
  /** keep scrolled to the bottom while the user is at the bottom (live feeds) */
  stickToEnd?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const atEnd = useRef(true);
  const headerH = header ? rowHeight + 2 : 0;
  const viewport = height - headerH;
  const [first, last] = visibleRange(scrollTop, viewport, rowHeight, items.length);

  useEffect(() => {
    const el = ref.current;
    if (stickToEnd && el && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [items.length, stickToEnd]);

  return (
    <div
      ref={ref}
      role="table"
      aria-label={ariaLabel}
      aria-rowcount={items.length}
      className="overflow-auto relative"
      style={{ height }}
      onScroll={(e) => {
        const el = e.currentTarget;
        setScrollTop(el.scrollTop);
        atEnd.current = el.scrollTop + el.clientHeight >= el.scrollHeight - rowHeight;
      }}
    >
      {header ? <div className="sticky top-0 z-10">{header}</div> : null}
      <div role="rowgroup" style={{ height: items.length * rowHeight, position: "relative" }}>
        {items.slice(first, last).map((item, k) => {
          const i = first + k;
          return (
            <div key={i} role="row" aria-rowindex={i + 1} style={{ position: "absolute", top: i * rowHeight, left: 0, right: 0, height: rowHeight }}>
              {renderRow(item, i)}
            </div>
          );
        })}
      </div>
    </div>
  );
}
