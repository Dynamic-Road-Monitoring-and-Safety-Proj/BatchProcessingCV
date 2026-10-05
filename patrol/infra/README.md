# Patrol infrastructure

One CloudFormation stack per stage, `patrol-dev` and `patrol-prod`, from [`stack.yaml`](stack.yaml). The tables
mirror `patrol/schema.py`; `tests/test_infra.py` fails if they drift or if the job role ever gains S3 write/delete.

Nothing in the stack runs or costs money while idle: on-demand tables, a Fargate task that only exists while a
run is in progress, schedules that stay `DISABLED` until `ScheduleState=ENABLED`. No NAT gateway, load balancer,
EC2 instance or VPC endpoint. Tasks use the default VPC's public subnets with a public IP.

| | dev | prod |
|---|---|---|
| Job can read | `patrol/`, `csv/`, `_pipeline_test/` | `patrol/`, `csv/` |
| Table deletion protection / point-in-time recovery | off | on |
| ECR repository emptied when the stack is deleted | yes | no |

## Shared variables

```bash
export AWS_PROFILE=rdcm AWS_REGION=ap-south-1 STAGE=dev
TAG=$(git rev-parse --short HEAD)
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC --query 'join(`,`, Subnets[].SubnetId)' --output text)
out() { aws cloudformation describe-stacks --stack-name patrol-$STAGE --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
```

## First deploy

The stack must exist before the image can be pushed (it creates the ECR repository). Schedules start disabled, so
the not-yet-pushed tag is never used.

```bash
aws cloudformation deploy --stack-name patrol-$STAGE --template-file patrol/infra/stack.yaml \
  --capabilities CAPABILITY_NAMED_IAM --tags project=patrol stage=$STAGE \
  --parameter-overrides Stage=$STAGE ImageTag=$TAG VpcId=$VPC SubnetIds=$SUBNETS
REPO=$(out RepositoryUri)
docker build --platform linux/arm64 --provenance=false --sbom=false -f patrol/Dockerfile -t $REPO:$TAG patrol/
aws ecr get-login-password | docker login --username AWS --password-stdin ${REPO%%/*}
docker push $REPO:$TAG
```

If this is the account's first ECS cluster, the create can fail with *"Unable to assume the service linked role"*:
ECS creates `AWSServiceRoleForECS` during that first attempt but not in time. Delete the rolled-back (empty) stack
and deploy again.

## Ship a code change

Push the new image first, then point the task definitions at it (other parameters keep their values):

```bash
TAG=$(git rev-parse --short HEAD); REPO=$(out RepositoryUri)
docker build --platform linux/arm64 --provenance=false --sbom=false -f patrol/Dockerfile -t $REPO:$TAG patrol/
docker push $REPO:$TAG
aws cloudformation deploy --stack-name patrol-$STAGE --template-file patrol/infra/stack.yaml \
  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides ImageTag=$TAG
```

## Run once by hand

Arguments after the image's entrypoint (`python -m patrol.run`) go in `command`; settings go in `environment`.

```bash
aws ecs run-task --cluster $(out ClusterName) --task-definition $(out TaskDefinition) --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$(out Subnets)],securityGroups=[$(out TaskSecurityGroup)],assignPublicIp=ENABLED}" \
  --overrides '{"containerOverrides":[{"name":"patrol",
      "environment":[{"name":"PATROL_ROOT","value":"_pipeline_test/e2e-1790862971/"}],
      "command":["--dry-run"]}]}'
aws logs tail $(out LogGroup) --since 15m --follow
```

Use `--task-definition $(out SweepTaskDefinition)` for a sweep, or `"command":["--mode","reprocess","--dt","2026-10-01"]`.

## Turn the schedules on or off

```bash
aws cloudformation deploy --stack-name patrol-$STAGE --template-file patrol/infra/stack.yaml \
  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides ScheduleState=ENABLED   # or DISABLED
```

## Tear down (dev only)

`aws cloudformation delete-stack --stack-name patrol-dev` removes everything, including the dev tables and their
data. Prod tables have deletion protection, so the same command fails for prod until it is switched off.

## Cost (ap-south-1, approximate)

| Item | Cost |
|---|---|
| Tables | $0 idle; about $0.7 per million writes |
| ECR image (212 MB, last 5 kept) | about $0.02-0.10 / month |
| One run (0.5 vCPU, 2 GB ARM, about 1-2 min incl. image pull) | about $0.001-0.002 |
| Schedules enabled: every 15 min plus a nightly sweep | about $2-4 / month |
| Logs (14-day retention) | cents |
