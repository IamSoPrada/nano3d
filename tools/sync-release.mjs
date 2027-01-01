#!/usr/bin/env node
/**
 * Dual-repository publisher for Nano3D:
 *   1. Pushes full dev history to `origin` (private dev repo `nano3d-dev`)
 *   2. Replays the new commits, without maintainer files, to `release`
 *      (public repo `nano3d`) via `git commit-tree`, so the two histories
 *      stay separate.
 *   3. Optionally tags & publishes matching GitHub Releases on BOTH repos
 *      (each tag pointing strictly to its own repo's commit graph!).
 *
 * Usage:
 *   node tools/sync-release.mjs
 *   node tools/sync-release.mjs --release v1.0.0 [--retag] [--title "..."] [--notes-file CHANGELOG.md]
 *   node tools/sync-release.mjs --dry-run
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// Internal maintainer-only files that never reach the public repo
const RELEASE_EXCLUDE = [
  'AGENTS.md',
  'CLAUDE.md',
  'GEMINI.md',
  '.github/copilot-instructions.md',
  'plans/*',
];

const args = process.argv.slice(2);
const flags = {
  branch: 'main',
  origin: 'origin',
  releaseRemote: 'release',
  releaseTag: null,
  retag: false,
  title: null,
  notesFile: 'CHANGELOG.md',
  dryRun: false,
  rootMessage: null,
};

for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--release' && args[i + 1]) flags.releaseTag = args[++i];
  else if (a === '--retag') flags.retag = true;
  else if (a === '--title' && args[i + 1]) flags.title = args[++i];
  else if (a === '--notes-file' && args[i + 1]) flags.notesFile = args[++i];
  else if (a === '--branch' && args[i + 1]) flags.branch = args[++i];
  else if (a === '--origin' && args[i + 1]) flags.origin = args[++i];
  else if (a === '--release-remote' && args[i + 1]) flags.releaseRemote = args[++i];
  else if (a === '--root-message' && args[i + 1]) flags.rootMessage = args[++i];
  else if (a === '--dry-run') flags.dryRun = true;
  else if (!a.startsWith('-') && !flags.releaseTag && /^v\d+\.\d+\.\d+/.test(a)) flags.releaseTag = a;
}

function run(cmd, cmdArgs, opts = {}) {
  return execFileSync(cmd, cmdArgs, {
    encoding: 'utf8',
    stdio: ['pipe', 'pipe', 'pipe'],
    ...opts,
  }).trim();
}

function runInherit(cmd, cmdArgs, opts = {}) {
  execFileSync(cmd, cmdArgs, { stdio: 'inherit', ...opts });
}

function tryRun(cmd, cmdArgs, opts = {}) {
  try {
    return run(cmd, cmdArgs, opts);
  } catch {
    return null;
  }
}

function parseGitHubSlug(remoteUrl) {
  const m = remoteUrl.match(/github\.com[:/]([^/]+\/[^/.]+?)(?:\.git)?$/i);
  return m ? m[1] : null;
}

function assertViewOnlyLicense(commitRef) {
  const licenseText = tryRun('git', ['show', `${commitRef}:LICENSE`]);
  if (!licenseText?.startsWith('Nano3D Source-Available License (View Only)')) {
    throw new Error(`ABORT: LICENSE at commit ${commitRef} is not the Nano3D Source-Available License (View Only).`);
  }
}

// The dev repo used to be called `nano3d`, which is now the public repo. A clone
// with the old `origin` address would publish the whole dev history.
function assertOriginIsPrivate(originSlug, releaseSlug) {
  const info = (slug) => JSON.parse(tryRun('gh', ['repo', 'view', slug, '--json', 'nameWithOwner,visibility']) || 'null');
  const origin = info(originSlug);
  const release = info(releaseSlug);
  if (!origin || !release) {
    throw new Error(`ABORT: cannot read the visibility of ${originSlug} and ${releaseSlug} with \`gh\`. Nothing was pushed.`);
  }
  if (origin.visibility !== 'PRIVATE' || origin.nameWithOwner === release.nameWithOwner) {
    throw new Error(
      `ABORT: origin is ${origin.nameWithOwner} (${origin.visibility}), but it must be the private dev repo. Nothing was pushed. Fix it with:\n` +
        `  git remote set-url origin https://github.com/IamSoPrada/nano3d-dev.git`
    );
  }
}

function getCommitMeta(commitSha) {
  const raw = run('git', ['log', '-1', '--format=%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI%x00%B', commitSha]);
  const [an, ae, ad, cn, ce, cd, ...rest] = raw.split('\0');
  const message = rest.join('\0').trim();
  return { an, ae, ad, cn, ce, cd, message };
}

function buildReleaseTree(commitSha) {
  const tmpIndex = path.join(
    os.tmpdir(),
    `nano3d-release-idx-${process.pid}-${Math.random().toString(36).slice(2)}`
  );
  try {
    const env = { ...process.env, GIT_INDEX_FILE: tmpIndex };
    run('git', ['read-tree', `${commitSha}^{tree}`], { env });
    run('git', ['rm', '-f', '--cached', '--ignore-unmatch', '-q', '--', ...RELEASE_EXCLUDE], { env });
    return run('git', ['write-tree'], { env });
  } finally {
    try {
      fs.unlinkSync(tmpIndex);
    } catch {}
  }
}

function createTreeCommit(treeSha, parentSha, meta, overrideMessage = null) {
  const cmdArgs = ['commit-tree', treeSha];
  if (parentSha) cmdArgs.push('-p', parentSha);
  const msg = (overrideMessage || meta.message || 'Sync release snapshot') + '\n';
  return run('git', cmdArgs, {
    input: msg,
    env: {
      ...process.env,
      GIT_AUTHOR_NAME: meta.an,
      GIT_AUTHOR_EMAIL: meta.ae,
      GIT_AUTHOR_DATE: meta.ad,
      GIT_COMMITTER_NAME: meta.cn,
      GIT_COMMITTER_EMAIL: meta.ce,
      GIT_COMMITTER_DATE: meta.cd,
    },
  });
}

function createAnnotatedTagObject(targetCommitSha, tagName, tagMessage, meta) {
  // Format required by `git mktag`
  const dateUnix = Math.floor(Date.parse(meta.cd) / 1000);
  const tzMatch = meta.cd.match(/([+-]\d{2}):?(\d{2})$/);
  const tz = tzMatch ? `${tzMatch[1]}${tzMatch[2]}` : '+0000';
  const tagPayload =
    `object ${targetCommitSha}\n` +
    `type commit\n` +
    `tag ${tagName}\n` +
    `tagger ${meta.cn} <${meta.ce}> ${dateUnix} ${tz}\n` +
    `\n` +
    `${tagMessage}\n`;
  return run('git', ['mktag'], { input: tagPayload });
}

function main() {
  const currentBranch = run('git', ['rev-parse', '--abbrev-ref', 'HEAD']);
  if (currentBranch !== flags.branch) {
    throw new Error(`Expected branch "${flags.branch}", currently on "${currentBranch}". Pass --branch ${currentBranch} to override.`);
  }

  const dirty = run('git', ['status', '--porcelain']);
  if (dirty) {
    if (flags.releaseTag) {
      throw new Error(`Working tree has uncommitted changes. Commit or stash before running --release:\n${dirty}`);
    }
    console.warn(`Warning: uncommitted local changes will NOT be pushed (pushing committed HEAD):\n${dirty}\n`);
  }

  const originUrl = tryRun('git', ['remote', 'get-url', flags.origin]);
  const releaseUrl = tryRun('git', ['remote', 'get-url', flags.releaseRemote]);
  if (!originUrl) throw new Error(`Remote "${flags.origin}" is not configured.`);
  if (!releaseUrl) {
    throw new Error(
      `Remote "${flags.releaseRemote}" is not configured. Add it via:\n` +
        `  git remote add ${flags.releaseRemote} https://github.com/<owner>/<release-repo>.git`
    );
  }

  const originSlug = parseGitHubSlug(originUrl);
  const releaseSlug = parseGitHubSlug(releaseUrl);
  const headSha = run('git', ['rev-parse', 'HEAD']);
  const headReleaseTree = buildReleaseTree(headSha);

  // Circuit breakers: nothing is pushed unless both hold
  assertViewOnlyLicense('HEAD');
  assertOriginIsPrivate(originSlug, releaseSlug);

  console.log(`[1/3] Pushing dev branch "${flags.branch}" (${headSha.slice(0, 7)}) -> ${flags.origin} (${originSlug || originUrl})`);
  if (!flags.dryRun) {
    runInherit('git', ['push', flags.origin, flags.branch]);
  }

  // Fetch release branch without pulling any dev tags
  console.log(`[2/3] Syncing public tree -> ${flags.releaseRemote} (${releaseSlug || releaseUrl})`);
  tryRun('git', ['fetch', '--no-tags', flags.releaseRemote, flags.branch]);
  const releaseTip = tryRun('git', ['rev-parse', '--verify', `${flags.releaseRemote}/${flags.branch}`]);

  let newReleaseTip = releaseTip;

  if (!releaseTip) {
    // First-time bootstrap: orphan root commit with no parent commits
    const meta = getCommitMeta(headSha);
    const rootMsg =
      flags.rootMessage ||
      (flags.releaseTag
        ? `Release ${flags.releaseTag} — Nano3D WebGPU 3D Engine`
        : `Initial release — Nano3D WebGPU 3D Engine`);
    console.log(`  Bootstrapping clean orphan root commit on ${flags.releaseRemote}/${flags.branch}...`);
    newReleaseTip = createTreeCommit(headReleaseTree, null, meta, rootMsg);
    console.log(`  Created orphan root commit ${newReleaseTip.slice(0, 7)} (0 parents, tree ${headReleaseTree.slice(0, 7)})`);
    if (!flags.dryRun) {
      runInherit('git', ['push', flags.releaseRemote, `${newReleaseTip}:refs/heads/${flags.branch}`]);
    }
  } else {
    const releaseTree = run('git', ['rev-parse', `${releaseTip}^{tree}`]);
    if (releaseTree === headReleaseTree) {
      console.log(`  ${flags.releaseRemote}/${flags.branch} (${releaseTip.slice(0, 7)}) is already up to date with HEAD.`);
    } else {
      // Find most recent dev commit on first-parent chain whose filtered release tree matches releaseTip's tree
      const recentCommits = run('git', ['rev-list', '--first-parent', '-n', '500', 'HEAD']).split('\n').filter(Boolean);
      let baseDevCommit = null;
      for (const sha of recentCommits) {
        if (buildReleaseTree(sha) === releaseTree) {
          baseDevCommit = sha;
          break;
        }
      }

      if (baseDevCommit) {
        const toReplay = run('git', ['rev-list', '--first-parent', '--reverse', `${baseDevCommit}..HEAD`])
          .split('\n')
          .filter(Boolean);
        console.log(`  Checking ${toReplay.length} dev commit(s) for replay onto ${flags.releaseRemote}/${flags.branch} (${releaseTip.slice(0, 7)})...`);
        let parent = releaseTip;
        let prevTree = releaseTree;
        for (const sha of toReplay) {
          assertViewOnlyLicense(sha);
          const tree = buildReleaseTree(sha);
          const meta = getCommitMeta(sha);
          const subject = meta.message.split('\n')[0];
          if (tree === prevTree) {
            console.log(`    ~ skipped internal-only commit ${sha.slice(0, 7)}  ${subject}`);
            continue;
          }
          parent = createTreeCommit(tree, parent, meta);
          prevTree = tree;
          console.log(`    + ${parent.slice(0, 7)}  ${subject}`);
        }
        newReleaseTip = parent;
      } else {
        // Fallback when dev history was amended/rebased: append clean snapshot on top of releaseTip
        console.log(`  Dev base commit not found (rebased/amended); appending clean tree snapshot onto ${releaseTip.slice(0, 7)}...`);
        const meta = getCommitMeta(headSha);
        newReleaseTip = createTreeCommit(headReleaseTree, releaseTip, meta);
        console.log(`    + ${newReleaseTip.slice(0, 7)}  ${meta.message.split('\n')[0]}`);
      }

      if (!flags.dryRun && newReleaseTip !== releaseTip) {
        runInherit('git', ['push', flags.releaseRemote, `${newReleaseTip}:refs/heads/${flags.branch}`]);
      }
    }
  }

  if (!flags.releaseTag) {
    console.log(`[3/3] Done! Both ${originSlug || flags.origin} and ${releaseSlug || flags.releaseRemote} are synced.`);
    return;
  }

  // Step 3: Tag & publish GitHub Release on BOTH repos (each tag anchored strictly to its own commit graph!)
  const tag = flags.releaseTag;
  const releaseTitle = flags.title || `Nano3D ${tag} — Zero-WASM WebGPU 3D Engine`;
  const notesPath = path.resolve(flags.notesFile);
  if (!fs.existsSync(notesPath)) {
    throw new Error(`Release notes file not found: ${notesPath}`);
  }
  const meta = getCommitMeta(headSha);

  console.log(`[3/3] Publishing release ${tag} to BOTH repositories...`);

  if (flags.retag && !flags.dryRun) {
    // Cleanly remove old release & tag on both repos first
    for (const slug of [originSlug, releaseSlug].filter(Boolean)) {
      tryRun('gh', ['release', 'delete', tag, '--repo', slug, '--yes']);
    }
    tryRun('git', ['tag', '-d', tag]);
    tryRun('git', ['push', flags.origin, `:refs/tags/${tag}`]);
    tryRun('git', ['push', flags.releaseRemote, `:refs/tags/${tag}`]);
  }

  if (!flags.dryRun) {
    // 1) Dev repo tag -> points to dev HEAD
    runInherit('git', ['tag', '-a', tag, headSha, '-m', releaseTitle]);
    runInherit('git', ['push', flags.origin, `refs/tags/${tag}`]);

    // 2) Clean release repo tag -> separate tag object pointing ONLY to newReleaseTip (zero dev ancestry!)
    const releaseTagObj = createAnnotatedTagObject(newReleaseTip, tag, releaseTitle, meta);
    runInherit('git', ['push', flags.releaseRemote, `${releaseTagObj}:refs/tags/${tag}`]);

    // 3) Create GitHub Releases on both repos
    for (const slug of [originSlug, releaseSlug].filter(Boolean)) {
      console.log(`  Creating GitHub Release ${tag} on ${slug}...`);
      runInherit('gh', [
        'release',
        'create',
        tag,
        '--repo',
        slug,
        '--title',
        releaseTitle,
        '--notes-file',
        notesPath,
      ]);
    }
  }

  console.log(`\nSUCCESS! Release ${tag} published cleanly to:`);
  console.log(`  - Dev repo:     https://github.com/${originSlug}/releases/tag/${tag} (commit ${headSha.slice(0, 7)})`);
  console.log(`  - Release repo: https://github.com/${releaseSlug}/releases/tag/${tag} (commit ${newReleaseTip.slice(0, 7)})`);
}

main();
