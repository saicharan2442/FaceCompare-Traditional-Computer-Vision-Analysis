"use client";

import { useEffect, useState } from "react";

interface Props {
  src: string | null;
  alt: string;
  width?: number | null;
  height?: number | null;
  scanning?: boolean;
  emptyHint: string;
}

/**
 * Specimen plate preview with a technical-drawing overlay: corner ticks plus
 * dimension callouts, exactly the way a measurement sheet annotates a part.
 */
export default function ImagePreview({
  src,
  alt,
  width,
  height,
  scanning = false,
  emptyHint,
}: Props) {
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);

  useEffect(() => {
    if (!src) {
      setNatural(null);
      return;
    }
    const image = new Image();
    image.onload = () => setNatural({ w: image.naturalWidth, h: image.naturalHeight });
    image.src = src;
    return () => {
      image.onload = null;
    };
  }, [src]);

  if (!src) {
    return (
      <div className="fc-slot relative flex aspect-[4/3] flex-col items-center justify-center gap-2 px-6 text-center">
        <img
          src="images/plate-empty.jpg"
          alt=""
          aria-hidden
          className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-[0.35] mix-blend-multiply"
        />
        <span className="fc-micro relative">no specimen loaded</span>
        <span className="relative max-w-[26ch] text-[12.5px] leading-relaxed text-ink-3">
          {emptyHint}
        </span>
      </div>
    );
  }

  const w = width ?? natural?.w ?? null;
  const h = height ?? natural?.h ?? null;

  return (
    <div className="fc-frame aspect-[4/3]">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={alt} />
      <span className="fc-corner fc-corner--tl" />
      <span className="fc-corner fc-corner--tr" />
      <span className="fc-corner fc-corner--bl" />
      <span className="fc-corner fc-corner--br" />
      {w && h ? (
        <>
          <span className="fc-callout bottom-2 left-2">
            {w} × {h} px
          </span>
          <span className="fc-callout top-2 right-2">
            {(w / h).toFixed(3)} : 1
          </span>
        </>
      ) : null}
      {scanning ? <span className="fc-sweep" /> : null}
    </div>
  );
}
