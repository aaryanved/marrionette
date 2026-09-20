# 8. Train on the CMU Motion Capture Database

Status: accepted

## Decision

Both the 2D-to-3D lifting model and the reference motions for the RL
pipeline come from the CMU Graphics Lab Motion Capture Database: 2,514 clips
across 112 subjects, ASF skeletons plus AMC motion, free for all uses with no
registration.

## Alternatives considered

- **Human3.6M**, the standard lifting benchmark. Requires an account, an
  academic affiliation and a signed licence, and redistribution is not
  permitted.
- **AMASS**, which the project brief names for the RL reference motions. Also
  registration-gated, per-dataset licences, no redistribution. Its CMU subset
  is a SMPL-fitted conversion of exactly the data used here.
- **3DPW, MPI-INF-3DHP**: same registration problem.
- **Synthetic motion only.** No licence question at all, and no realism
  either: a policy trained to track procedurally generated motion has never
  seen how a person actually shifts weight.

## Reason

A benchmark number nobody can reproduce is not a benchmark. Every gated
dataset would mean the training scripts in this repository fail for anyone
who runs them, and the published results would have to be taken on trust.
CMU can be downloaded by a script in this repository, so `bench/RESULTS.md`
is reproducible from a clean checkout.

The trade-off is real and worth stating plainly: CMU is 120 Hz optical mocap
of a joint-angle skeleton, not SMPL body meshes, and its subjects are less
diverse than AMASS's aggregate. For lifting that matters little, since the
2D half of each training pair is synthesized by projecting through
randomized cameras anyway. For the balance policy it means the reference
motions are a narrower slice of human movement than AMASS would give, which
is recorded in the known-limitations section rather than papered over.

## What would change it

A reproducibility story for AMASS: a licence that permits redistribution, or
a download script a third party can run without an account. The ingestion
code is already separate from the training code precisely so a second source
can be added beside CMU rather than replacing it.
