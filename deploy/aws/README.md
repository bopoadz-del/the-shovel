# AWS deploy — document bytes

`.github/workflows/deploy-aws.yml` builds one image and rolls the existing
ECS service `the-fork` on cluster `cerebrum` (`us-west-2`). It reuses the
task definition that is already on the service. It does not create a volume,
and it does not change IAM. Storage is whatever that task definition mounts:
the live task definition mounts an EFS volume (access point, transit
encryption on) read-write at `/app/data`, which is `DATA_DIR`. The document
byte store is therefore on EFS, and restoring it means restoring that file
system from its backup, not copying files out of a container.

Uploaded document bytes used to live only under `DATA_DIR` on that disk. A
new task can start without them. This build adds a filesystem byte store
and a startup guard. It does not add an S3 client.

## Do not turn the guard on before the volume exists

`REQUIRE_DURABLE_DOCUMENT_STORE` defaults to unset.

- Unset: production boots, logs that the guard is **not enforcing**, and
  still accepts uploads on `DOCUMENT_BYTE_STORE=local` (the container disk
  when `DATA_DIR` is not a separate mount; on the live task `DATA_DIR` is
  the EFS mount). Setting the flag before a volume is mounted makes the process exit at
  startup and the service will not become healthy.
- Set to `1` only after `DOCUMENT_BYTE_STORE=efs` and the mount check
  succeeds. The check compares mount identity with the container root
  (device, mount point, filesystem type) and writes, reads, and deletes a
  probe file. A directory that merely exists is not enough.

The web process and the ingest worker run the same guard
(`app.main._validate_startup_env`).

`DOCUMENT_BYTE_STORE=efs` is checked even when the flag is unset. Leave the
backend at `local` until the mount is actually attached. Selecting `efs`
against the container disk refuses to boot.

## Owner steps — EFS

Do these in the AWS console or CLI. The deploy workflow will not do them.

1. Create an EFS file system in `us-west-2`, in the same VPC as the ECS
   service, with a security group that allows NFS (2049) from the task
   security group.
2. Add an EFS volume to the **web** task definition and to the **worker**
   task definition if the worker runs as its own task. Mount it at one
   path, for example `/mnt/efs/documents`. Use an access point if you want
   a fixed uid.
3. Set on both tasks:
   - `DOCUMENT_STORE_ROOT=/mnt/efs/documents`
   - `DOCUMENT_BYTE_STORE=efs`
   - Leave `REQUIRE_DURABLE_DOCUMENT_STORE` unset for the first boot.
4. Deploy this image (or roll the service after the task definition
   revision is current). Confirm the task is healthy and the log contains
   `document byte store: efs mount verified`.
5. Copy any bytes that are still on the old disk onto the mount. See
   `docs/document-bytes-migration.md`. Rows keep their `file_path`.
6. Set `REQUIRE_DURABLE_DOCUMENT_STORE=1` and roll again. From then on a
   task whose mount is missing or is the container filesystem will not
   start, and it will not accept uploads onto ephemeral disk.

The task execution role needs `elasticfilesystem:ClientMount` (and
`ClientWrite` if the access point requires it) on that file system. The
application itself uses the mount as a directory; it does not call the EFS
API.

## Steps 3 and 6 as a workflow — `durable-store-rollout.yml`

Once the volume is mounted (steps 1–2), steps 3 and 6 are one dispatch
each. `scripts/durable_store_rollout.py` renders the next revision from the
task definition that is on each service. It reads the EFS mount path from
that definition, so it never names a path.

1. Dispatch `stage=efs apply=false`. Read the printed setting names and values.
2. Dispatch `stage=efs apply=true`. This registers a web revision and an
   ingest revision. It rolls the web service, then requires a stable
   service, `/livez` 200, and an `efs mount verified` log line from the new
   boot. If any of those fails, it puts the web service back on the serving
   revision and the run fails.
3. Do step 5 (copy old bytes), if any are left.
4. Dispatch `stage=enforce apply=true`. This is refused unless the efs
   stage is already on the task definition.

Rollback: dispatch `stage=off apply=true`. It removes all three settings
from both families, and the task boots as before (the guard logs "not
enforcing"). For a faster web-only rollback, run `aws ecs update-service`
with the earlier revision.

With `enforce` on, a missing or unmounted volume stops the boot. If the
EFS mount fails, ECS cannot start the task at all. If `/app/data` turns out
to be the container's own disk, the guard raises at startup and the process
exits. It never falls back to the container disk. The ingest job
(`scripts/p1b_ingest_drive_server.py`) carries the same settings but does not
run the startup guard yet.

## Owner steps — S3, if you choose that instead

S3 is not implemented in this build. There is no client, no bucket config,
and no fallback that pretends to store an object. A follow-up has to add a
backend and these IAM actions on the document bucket, on the **task role**
(not only the execution role):

- `s3:PutObject`
- `s3:GetObject`
- `s3:DeleteObject`
- `s3:ListBucket` (for the absence check; a missing key must be
  distinguishable from an access-denied response)

Do not point `DOCUMENT_BYTE_STORE` at `s3`. The process will refuse to
start. Keep `local` or `efs` until that backend exists.

Until then, EFS (or another mounted volume) is the durable store this
image can use.

## GitHub sign-in to AWS

The workflows hold no AWS key. GitHub gives each run a signed token, AWS
checks it against `trust-policy.json`, and the run gets temporary credentials.
They last for the time the workflow asks for (1 hour unless it says otherwise,
at most 6 hours) and AWS does not end them when the job ends. A workflow with
an open-ended wait asks for 6 hours, the longest a job may run. To cut off
credentials that leaked, use "Revoke active sessions" on the role in the IAM
console. Only runs started from `main` of this repository are trusted; a
dispatch from another branch is refused.

There are two roles:

| Repository variable | Policy | Used by |
|---|---|---|
| `AWS_DEPLOY_ROLE_ARN` | `permissions-deploy.json` | the workflows that push an image to ECR |
| `AWS_OPS_ROLE_ARN` | `permissions-ops.json` | every other workflow that calls AWS |

The deploy role cannot read a secret or start a task. The ops role cannot
push an image. A job whose variable is empty stops before it signs in and
names the variable.

A job that signs in runs no code from a ref that somebody typed in. The runner
executes only the workflow's own commit; another ref is build input and runs
inside a container.

Do these steps in this order. Steps 1 to 6 must be done before the merge: the
merge itself deploys. Run steps 1 to 5 from this directory, on the branch that
is to be merged, signed in to AWS as an administrator, in region `us-west-2`.

1. Set the account id, and register GitHub as an identity provider. Skip the
   second command if the first list already shows
   `token.actions.githubusercontent.com`.

   ```bash
   export AWS_REGION=us-west-2 ACCOUNT_ID=<ACCOUNT_ID>
   aws iam list-open-id-connect-providers
   aws iam create-open-id-connect-provider \
     --url https://token.actions.githubusercontent.com \
     --client-id-list sts.amazonaws.com
   ```

2. Collect the names the policies are limited to. This prints role, secret and
   log group names; it reads no secret and no setting value.

   ```bash
   NAMES='roles:[taskRoleArn,executionRoleArn],logs:containerDefinitions[].logConfiguration.options."awslogs-group"'
   WEB=$(aws ecs describe-services --cluster cerebrum --services the-fork \
     --query 'services[0].taskDefinition' --output text)
   aws ecs describe-task-definition --task-definition "$WEB" --output json \
     --query "taskDefinition.{$NAMES,refs:containerDefinitions[].secrets[].valueFrom}" > /tmp/tasks.json
   aws ecs describe-task-definition --task-definition the-fork-ingest --output json \
     --query "taskDefinition.{$NAMES}" >> /tmp/tasks.json
   ```

3. Fill the placeholders and read the three results before you use them. The
   repository's name and ids come from GitHub; do not type them.

   ```bash
   gh api repos/bopoadz-del/the-shovel > /tmp/repo.json
   for p in trust-policy permissions-deploy permissions-ops; do
     jq --arg account "$ACCOUNT_ID" --slurpfile repo /tmp/repo.json \
       --slurpfile tasks /tmp/tasks.json -f fill-policy.jq "$p.json" > "/tmp/$p.json"
   done
   ```

   If a secret uses its own KMS key and not `aws/secretsmanager`, the ops role
   also needs `kms:Decrypt` and `kms:GenerateDataKey` on that key.

4. Confirm the subject GitHub really sends. This runs a small workflow on a
   throwaway branch. It prints the `sub` claim, never the token, and does not
   call AWS.

   ```bash
   git switch -c oidc-subject-check
   cp print-oidc-subject.yml ../../.github/workflows/
   git add ../../.github/workflows/print-oidc-subject.yml
   git commit -m "Print the sign-in subject"
   git push origin oidc-subject-check
   ```

   Wait until the `print-oidc-subject` run is finished, then compare and clean
   up:

   ```bash
   RUN=$(gh run list --repo bopoadz-del/the-shovel --branch oidc-subject-check \
     --json databaseId,name --jq 'map(select(.name == "print-oidc-subject"))[0].databaseId')
   SENT=$(gh run view "$RUN" --repo bopoadz-del/the-shovel --log | grep -o 'sub=repo:[^[:space:]]*' | cut -d= -f2-)
   WANT=$(jq -r '.Statement[0].Condition.StringEquals["token.actions.githubusercontent.com:sub"]' /tmp/trust-policy.json)
   printf 'GitHub sends: %s\nAWS expects:  %s\n' "$SENT" "$WANT"
   [ "${SENT%:ref:*}" = "${WANT%:ref:*}" ] && echo SAME || echo "DIFFERENT, stop here"
   git switch - && git branch -D oidc-subject-check
   git push origin --delete oidc-subject-check
   ```

   Only the branch at the end may differ. On `DIFFERENT`, do not go on: set the
   `sub` in `/tmp/trust-policy.json` to the text GitHub sends, with `main` in
   place of `oidc-subject-check`, and compare again.

5. Create the two roles.

   ```bash
   for r in deploy ops; do
     aws iam create-role --role-name "shovel-github-$r" \
       --assume-role-policy-document file:///tmp/trust-policy.json \
       --max-session-duration 21600
     aws iam put-role-policy --role-name "shovel-github-$r" \
       --policy-name "shovel-github-$r" \
       --policy-document "file:///tmp/permissions-$r.json"
   done
   ```

6. Set the two repository variables.

   ```bash
   gh variable set AWS_DEPLOY_ROLE_ARN --repo bopoadz-del/the-shovel \
     --body "arn:aws:iam::$ACCOUNT_ID:role/shovel-github-deploy"
   gh variable set AWS_OPS_ROLE_ARN --repo bopoadz-del/the-shovel \
     --body "arn:aws:iam::$ACCOUNT_ID:role/shovel-github-ops"
   ```

7. Merge. The deploy that follows is the first use of the deploy role. If AWS
   refuses it, the run stops before the live service changes.

8. Run one read-only workflow. It uses the ops role to start a task and read
   its log.

   ```bash
   gh workflow run project-inventory.yml --repo bopoadz-del/the-shovel \
     --ref main -f project_id=<PROJECT_ID>
   ```

9. When both runs are green, delete the old keys. Deactivate the key first
   (`<CI_USER>` is the IAM user that owns it), wait for the next deploy to
   pass, then delete it. Keep the key if anything outside this repository
   still uses it.

   ```bash
   aws iam list-access-keys --user-name <CI_USER>
   aws iam update-access-key --user-name <CI_USER> --access-key-id <KEY_ID> --status Inactive
   gh secret delete AWS_ACCESS_KEY_ID --repo bopoadz-del/the-shovel
   gh secret delete AWS_SECRET_ACCESS_KEY --repo bopoadz-del/the-shovel
   aws iam delete-access-key --user-name <CI_USER> --access-key-id <KEY_ID>
   ```

If sign-in fails with `Not authorized to perform sts:AssumeRoleWithWebIdentity`,
the `sub` on the role is not the one GitHub sent. Compare them with step 4,
using `/tmp/trust-policy.json` from the role itself:

```bash
aws iam get-role --role-name shovel-github-deploy \
  --query Role.AssumeRolePolicyDocument --output json > /tmp/trust-policy.json
```

Three things change the `sub`. The run was not started from `main`: start it
from `main`. The repository was renamed or moved to another owner: run step 3
again. A job gained an `environment:`: it then sends
`repo:<owner>@<owner id>/<repo>@<repo id>:environment:<name>`, and that value has
to be added to `trust-policy.json`. Put the new file on both roles with
`aws iam update-assume-role-policy --role-name <ROLE> --policy-document file:///tmp/trust-policy.json`.

When a workflow starts to make a new AWS call, add the action to the policy
file and run step 3 and `put-role-policy` again.
`tests/test_workflows_sign_in_to_aws_with_oidc.py` fails until the file covers
the call. It reads `aws` commands in workflow steps, in the shell and Python
scripts those steps start, in the modules those import from `scripts/`, and in
Python written inside a step. It also fails on a call it cannot read: a service
or verb held in a variable, or `boto3`. It does not read calls made by a
third-party action or inside a container, or a command whose first word is held in a variable
(`$AWS iam ...`).
