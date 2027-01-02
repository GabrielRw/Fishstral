/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_BASE_PATH?: string;
  readonly VITE_STATIC_ONLY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
