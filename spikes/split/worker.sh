#!/bin/sh
# Runs inside the VM: fetches llama.cpp from the host Mac and lends this machine to it.
# Extra arguments go to the engine, for example: ... | sh -s -- -d CPU
set -eu

# The engine's link has no password or encryption, so only ever listen on UTM's Shared Network.
address=$(ifconfig | awk '/inet 192\.168\.64\./ { print $2; exit }')
if [ -z "$address" ]; then
	echo "This VM is not on UTM's Shared Network. Not starting." >&2
	exit 1
fi

folder=$(mktemp -d "${TMPDIR:-/tmp}/exomesh.XXXXXX")
curl -sS --fail -o "$folder/llama.tar.gz" http://192.168.64.1:8642/llama.tar.gz
tar xzf "$folder/llama.tar.gz" -C "$folder" --strip-components 1

echo "Lending this VM ($address) to the Mac. Leave this window open. Ctrl-C stops it."
# UTM's virtual GPU cannot do matrix maths, so llama.cpp would leave the weights on the Mac.
exec "$folder/ggml-rpc-server" -H "$address" -p 50052 -d CPU "$@"
