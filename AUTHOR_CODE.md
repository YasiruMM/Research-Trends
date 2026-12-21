# Author-code versions of P20, P21 and P24

These files import pinned public author components. Git and Python 3.11 are required. Install dependencies with `python -m pip install -r requirements-author.txt`.

Run each file separately, for example `python P20_U_Hop.py`. Add `--smoke` for a quick check. The first run fetches the pinned author source into `.author_sources/`. Results are saved in `author_results/Pxx/`.

The U-Hop and U-Hop+ training loops are adapted for CPU and use 20 steps. These coursework adaptations run on binarised MNIST and the shuffled control. The P24 variant uses a linear kernel. The settings differ from the earlier coursework implementations and are recorded with the results.
