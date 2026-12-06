import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));

// napi's name for each target's package, as `napi create-npm-dirs` makes them.
const PLATFORM = {
  'aarch64-apple-darwin': 'darwin-arm64',
  'x86_64-apple-darwin': 'darwin-x64',
  'x86_64-unknown-linux-gnu': 'linux-x64-gnu',
  'aarch64-unknown-linux-gnu': 'linux-arm64-gnu',
  'x86_64-unknown-linux-musl': 'linux-x64-musl',
  'aarch64-unknown-linux-musl': 'linux-arm64-musl',
  'x86_64-pc-windows-msvc': 'win32-x64-msvc',
};

// Without these, npm installs the package without any native binary, and it can't load.
test('the package depends on every target binary, at its own version', () => {
  const expected = Object.fromEntries(
    pkg.napi.targets.map((target) => {
      assert.ok(PLATFORM[target], `no package name known for ${target}`);
      return [`${pkg.name}-${PLATFORM[target]}`, pkg.version];
    }),
  );
  assert.deepEqual(pkg.optionalDependencies, expected);
});
