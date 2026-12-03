#!/bin/bash
cd /home/ubuntu/investigacion/experimentacion/src/mechanisms

# Fix sr.py
sed -i 's/^from esn_core/from ..esn_core/g' sr.py
sed -i 's/^from metrics/from ..metrics/g' sr.py

# Fix raft.py
sed -i 's/^from esn_core/from ..esn_core/g' raft.py
sed -i 's/^from metrics/from ..metrics/g' raft.py

# Fix ens.py
sed -i 's/^from esn_core/from ..esn_core/g' ens.py
sed -i 's/^from metrics/from ..metrics/g' ens.py

# Fix cao.py
sed -i 's/^from esn_core/from ..esn_core/g' cao.py
sed -i 's/^from metrics/from ..metrics/g' cao.py

# Fix ale.py
sed -i 's/^from esn_core/from ..esn_core/g' ale.py
sed -i 's/^from metrics/from ..metrics/g' ale.py

# Fix ana.py
sed -i 's/^from esn_core/from ..esn_core/g' ana.py
sed -i 's/^from metrics/from ..metrics/g' ana.py

echo "All imports fixed"
