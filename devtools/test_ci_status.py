#!/usr/bin/env python3
"""Release gates reject wrong commits, missing jobs and skipped test steps."""

from copy import deepcopy
import unittest

from devtools.ci_status import assess,expected_jobs,REQUIRED_STEPS,validate_receipt


class CIReceipts(unittest.TestCase):
    def records(self):
        sha='a'*40;repo='example/matterweave'
        run=dict(id=1,head_sha=sha,head_repository=dict(full_name=repo),path='.github/workflows/package.yml',event='push',status='completed',conclusion='success')
        jobs=[dict(id=i+1,name=name,head_sha=sha,status='completed',conclusion='success',steps=[dict(name=step,status='completed',conclusion='success') for step in REQUIRED_STEPS]) for i,name in enumerate(sorted(expected_jobs()))]
        return sha,repo,run,jobs

    def test_complete_success_and_failed_attempt_replaced_by_actual_rerun(self):
        sha,repo,run,jobs=self.records();failed=deepcopy(jobs[0]);failed.update(id=0,conclusion='failure')
        receipt=assess(run,[failed,*jobs],repo,sha);validate_receipt(receipt,repo,sha)
        self.assertEqual(receipt['successful_jobs'],12)

    def test_missing_job_and_skipped_required_step_cannot_pass(self):
        sha,repo,run,jobs=self.records()
        self.assertEqual(assess(run,jobs[:-1],repo,sha)['state'],'failure')
        jobs[0]['steps'][0]['conclusion']='skipped'
        receipt=assess(run,jobs,repo,sha);receipt['state']='success'
        with self.assertRaises(ValueError):validate_receipt(receipt,repo,sha)

    def test_wrong_commit_and_later_failed_attempt_cannot_pass(self):
        sha,repo,run,jobs=self.records();receipt=assess(run,jobs,repo,sha)
        with self.assertRaises(ValueError):validate_receipt(receipt,repo,'b'*40)
        newer=deepcopy(jobs[0]);newer.update(id=100,conclusion='failure')
        self.assertEqual(assess(run,[*jobs,newer],repo,sha)['state'],'failure')


if __name__=='__main__':unittest.main()
