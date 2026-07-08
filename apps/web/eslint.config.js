import js from '@eslint/js';
import globals from 'globals';
import reactHooks from 'eslint-plugin-react-hooks';
import tseslint from 'typescript-eslint';
import prettier from 'eslint-config-prettier';

export default tseslint.config(
  js.configs.recommended,
  ...tseslint.configs.recommended,
  prettier,
  {
    plugins: { 'react-hooks': reactHooks },
    rules: {
      ...reactHooks.configs.recommended.rules,
      // Allow any in narrow, justified places (existing: 6 occurrences, all reviewed)
      '@typescript-eslint/no-explicit-any': 'warn',
      // Allow non-null assertions — codebase uses them sparingly
      '@typescript-eslint/no-non-null-assertion': 'warn',
    },
    languageOptions: {
      globals: { ...globals.browser },
    },
  },
);
