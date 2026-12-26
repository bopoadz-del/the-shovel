# Fills the placeholders of a policy in this directory.
#
#   jq --arg account <12 digits> --slurpfile tasks tasks.json -f fill-policy.jq <policy>.json
#
# tasks.json holds one object per task definition, {roles, refs, logs}: names
# only, as the commands in README.md print them. A list placeholder becomes
# the ARNs found there. A statement left with no resource is dropped, because
# the tasks use nothing of that kind.
def arns($xs): $xs | map(select(. != null and . != "")) | unique;
def field($name): [$tasks[][$name] // [] | .[]];
def lists: {
  "<TASK_ROLE_ARNS>": arns(field("roles")),
  "<LOG_GROUP_ARNS>": arns(field("logs") | map(select(. != null) | "arn:aws:logs:us-west-2:\($account):log-group:\(.):*")),
  "<SECRET_ARNS>": arns(field("refs") | map(select(startswith("arn:aws:secretsmanager:")) | split(":")[:7] | join(":"))),
  "<PARAMETER_ARNS>": arns(field("refs") | map(
    if startswith("arn:aws:ssm:") then .
    elif startswith("arn:") then empty
    else "arn:aws:ssm:us-west-2:\($account):parameter/\(ltrimstr("/"))" end))
};
if ($account | test("^[0-9]{12}$")) then . else error("account must be 12 digits") end
| lists as $lists
| .Statement |= map(
    if (.Resource | type) == "array"
    then .Resource |= (map($lists[.] // [.] | .[]) | unique)
    else . end
    | select(.Resource != []))
| walk(if type == "string" then gsub("<ACCOUNT_ID>"; $account) else . end)
