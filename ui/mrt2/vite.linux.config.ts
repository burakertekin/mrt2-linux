// Linux build variant (mrt2 app, native plan Phase 4): mirrors jam/collider's
// vite.linux.config.ts. Swaps @vitejs/plugin-react-swc (native @swc/core binary,
// macOS-lockfile-coupled) for esbuild's automatic JSX runtime — no SWC, no Babel,
// no native deps. The Radix/Tailwind UI + @magenta-rt/common workspace package
// resolve from the hoisted examples/node_modules; Tailwind runs via config/postcss.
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
  server: {port: 62422, fs: {allow: ['..']}},
  logLevel: 'info',
  // No @vitejs/plugin-react: it needs @babel/core, absent in the macOS-pinned
  // workspace on Linux (silently no-ops -> esbuild classic JSX -> "React is not
  // defined"). esbuild's AUTOMATIC runtime matches tsconfig "jsx": "react-jsx".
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
