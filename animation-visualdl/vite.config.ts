import fs from 'node:fs';
import path from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * 构建后生成兼容 file:// 直接双击打开的经典脚本入口（无 type="module"、无 crossorigin），
 * 同时支持 Vite dev server (npm run dev) 直接访问 "/" 重定向至 dev.html。
 */
function fileProtocolCompatPlugin(): Plugin {
  return {
    name: 'file-protocol-compat',
    configureServer(server) {
      server.middlewares.use((req, _res, next) => {
        if (req.url === '/' || req.url === '/index.html') {
          req.url = '/dev.html';
        }
        next();
      });
    },
    closeBundle() {
      const rootDir = __dirname;
      const distDir = path.resolve(rootDir, 'dist');
      const bundleDir = path.resolve(rootDir, 'bundle');

      const jsSrc = path.join(distDir, 'assets', 'app.js');
      const cssSrc = path.join(distDir, 'assets', 'app.css');

      if (!fs.existsSync(jsSrc) || !fs.existsSync(cssSrc)) return;

      fs.mkdirSync(bundleDir, { recursive: true });
      fs.copyFileSync(jsSrc, path.join(bundleDir, 'app.js'));
      fs.copyFileSync(cssSrc, path.join(bundleDir, 'app.css'));

      const makeHtml = (prefix: string) => `<!DOCTYPE html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Modern LLM 张量形状与数据流 — VisualDL-Kit 对比版</title>
    <link rel="stylesheet" href="${prefix}app.css" />
  </head>
  <body>
    <div id="root"></div>
    <script defer src="${prefix}app.js"></script>
  </body>
</html>
`;

      // 1. 根目录 index.html（与原版 animation/index.html 一致，直接双击即可打开）
      fs.writeFileSync(path.join(rootDir, 'index.html'), makeHtml('./bundle/'), 'utf8');
      // 2. dist/index.html（同时兼容 dist 内直接双击打开及 vite preview）
      fs.writeFileSync(path.join(distDir, 'index.html'), makeHtml('./assets/'), 'utf8');
      const devOut = path.join(distDir, 'dev.html');
      if (fs.existsSync(devOut)) fs.unlinkSync(devOut);
    },
  };
}

export default defineConfig({
  base: './',
  define: {
    PACKAGE_VERSION: JSON.stringify('3.2.2'),
  },
  plugins: [react(), fileProtocolCompatPlugin()],
  server: {
    port: 5178,
    open: false,
  },
  build: {
    cssCodeSplit: false,
    rollupOptions: {
      input: path.resolve(__dirname, 'dev.html'),
      output: {
        format: 'iife',
        inlineDynamicImports: true,
        entryFileNames: 'assets/app.js',
        chunkFileNames: 'assets/[name].js',
        assetFileNames: (assetInfo) => {
          if (assetInfo.name && assetInfo.name.endsWith('.css')) {
            return 'assets/app.css';
          }
          return 'assets/[name][extname]';
        },
      },
    },
  },
});
