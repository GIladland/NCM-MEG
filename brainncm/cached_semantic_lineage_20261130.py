"""Validate frozen supervision production, not unused downloaded producer weights."""
def validate_lineage(release,targets,*,release_sha256,repo,revision,official_shards):
 if release.get('status')!='VERIFIED_RELEASE_DOWNLOAD' or release.get('repo')!=repo or release.get('revision')!=revision:raise ValueError('Unverified/wrong released target producer')
 if any(release['files'].get(name)!=digest for name,digest in official_shards.items()):raise ValueError('Released producer fingerprints changed')
 if targets.get('status')!='PASSED_QWEN_TARGET_PREPARATION' or targets.get('repo')!=repo or targets.get('revision')!=revision:raise ValueError('Wrong target production receipt')
 if targets.get('release_manifest_sha256')!=release_sha256:raise ValueError('Producer-to-target lineage broken')
 if targets.get('fitted_optimizer_updates')!=0 or targets.get('MEG_arrays_read') is not False or targets.get('protected_opened') is not False:raise ValueError('Unknown/fitted/MEG-exposed target producer')
 if targets.get('dimensions')!=1536 or targets['roles']['train']['rows']!=11092 or targets['roles']['validation']['rows']!=278:raise ValueError('Target dimension/cohort changed')
 return True
