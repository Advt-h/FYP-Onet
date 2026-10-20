import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#F9F9FC",
        surface: "#FFFFFF",
        border: "#E4E4EA",
        text: "#24242B",
        muted: "#6B6B76",
        accent: {
          DEFAULT: "#4F5FD6",
          dark: "#3E4CB0",
          soft: "#ECEEFC",
        },
        success: { DEFAULT: "#3FA66B", soft: "#E9F7EF" },
        warning: { DEFAULT: "#D99A2B", soft: "#FBF1E0" },
        danger: { DEFAULT: "#D6553A", soft: "#FBEAE5" },
      },
      fontFamily: {
        display: ["Lexend", "system-ui", "sans-serif"],
        body: ["Public Sans", "system-ui", "sans-serif"],
      },
      borderRadius: {
        card: "14px",
      },
    },
  },
  plugins: [],
};

export default config;
