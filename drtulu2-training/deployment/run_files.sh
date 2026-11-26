# Shared run files and Prime-RL topology for the Bash submission scripts.
read_layout() {
    local layout
    layout=$(taplo get -f "$config" -o json deployment | jq -er '
      select(.type == "multi_node") |
      [.num_train_nodes, .num_infer_nodes, (.num_infer_replicas // 1), (.gpus_per_node // 8)] |
      select(all(.[]; type == "number" and . == floor and . > 0)) | @tsv') || {
        echo "Expected a multi-node training TOML with positive integer GPU and node counts" >&2
        return 1
    }
    local infer replicas
    read -r train infer replicas gpus <<<"$layout"
    nodes=$((train + infer * replicas))
}

stage_run() {
    local node_script=$1
    mkdir -p -- "$(dirname "$output")"
    mkdir -- "$output"
    mkdir -- "$output/launch"
    cp -- "$config" "$output/launch/rl.toml"
    cp -- "$root/deployment/worker.py" "$output/launch/worker.py"
    cp -- "$node_script" "$output/launch/node.sh"
}
