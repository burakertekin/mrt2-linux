// Linux build variant: swaps @vitejs/plugin-react-swc (native @swc/core binary,
// macOS-lockfile-coupled) for @vitejs/plugin-react (pure JS, no native deps).
// Produced by MRT2 Live Phase 0 A8 probe; basis for the Phase 3 Linux build script.
import {defineConfig} from 'vite';
import path from 'path';
import {fileURLToPath} from 'url';
import {viteSingleFile} from 'vite-plugin-singlefile';
import {execSync} from 'child_process';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const abs = (relativePath: string) =>
  path.resolve(__dirname, '..', relativePath);

const commitHash = (() => {
  try {
    return execSync('git rev-parse --short HEAD').toString().trim();
  } catch (e) {
    return 'unknown';
  }
})();

export default defineConfig(() => ({
  define: {
    __COMMIT_HASH__: JSON.stringify(commitHash),
  },
  base: './',
  server: {port: 62419, fs: {allow: ['..']}},
  logLevel: 'info',
  // No @vitejs/plugin-react: it needs @babel/core, which the macOS-pinned workspace
  // doesn't install on Linux (silently no-ops -> esbuild falls back to classic JSX ->
  // bare React.createElement -> "React is not defined"). Let esbuild transform JSX with
  // the AUTOMATIC runtime (matches tsconfig "jsx": "react-jsx"); no SWC, no Babel needed.
  esbuild: {jsx: 'automatic'},
  plugins: [viteSingleFile()],
  resolve: {
    alias: {
      '@': abs('src'),
      '@magenta-rt/common': path.resolve(__dirname, '../../../common/react_ui/index.ts'),
    },
  },
  css: {postcss: abs('config')},
  publicDir: abs('public'),
  build: {outDir: abs('dist'), emptyOutDir: true, minify: false},
}));
