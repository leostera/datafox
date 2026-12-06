// Run after `napi prepublish`, which adds each target's package to `optionalDependencies`:
// without them npm installs the package without a native binary, and it can't load.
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

const problems = [];
const deps = pkg.optionalDependencies ?? {};
for (const target of pkg.napi.targets) {
  const name = `${pkg.name}-${PLATFORM[target] ?? `<unknown ${target}>`}`;
  if (deps[name] !== pkg.version) {
    problems.push(`${name}: wanted ${pkg.version}, found ${deps[name] ?? 'nothing'}`);
  }
}
if (problems.length > 0) {
  console.error(`${pkg.name}@${pkg.version} would install without its native binaries:`);
  for (const problem of problems) console.error(`  ${problem}`);
  process.exit(1);
}
console.log(`${pkg.name}@${pkg.version} depends on all ${pkg.napi.targets.length} native binaries`);
