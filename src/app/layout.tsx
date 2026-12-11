import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import "./globals.css";
import "@/styles/global.css";

export const metadata: Metadata = {
  title: "FaceCompare — Traditional Computer Vision Analysis",
  description:
    "Local, CPU-only comparison of two facial images using classical computer vision: Haar detection, geometric measurement, LBP texture statistics and ORB correspondence. Visual similarity only — identity is not established.",
  keywords: [
    "computer vision",
    "face comparison",
    "Haar cascade",
    "LBP",
    "ORB",
    "SSIM",
    "local processing",
  ],
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#14161a",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-paper text-ink antialiased">{children}</body>
    </html>
  );
}
