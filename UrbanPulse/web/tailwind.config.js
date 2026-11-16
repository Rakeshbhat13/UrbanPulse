/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: { DEFAULT: '#0B0F14', card: '#151C24', hover: '#1C2530' },
        accent: { DEFAULT: '#35D6C0', dim: '#35D6C040' },
        secondary: { DEFAULT: '#648CFF', dim: '#648CFF40' },
        warn: { DEFAULT: '#F5B942', dim: '#F5B94240' },
        crit: { DEFAULT: '#F05B67', dim: '#F05B6740' },
        txt: { DEFAULT: '#E8EDF2', muted: '#7A8BA0', dim: '#4A5568' },
      },
      fontFamily: { sans: ['Inter', 'system-ui', 'sans-serif'] },
      boxShadow: {
        glow: '0 0 20px rgba(53,214,192,0.08)',
        'glow-crit': '0 0 20px rgba(240,91,103,0.12)',
      },
    },
  },
  plugins: [],
};
