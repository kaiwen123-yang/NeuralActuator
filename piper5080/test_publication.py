"""Exercise only the reporting transport using fake Git replies on the Windows host."""
import subprocess
import unittest
from unittest.mock import patch
import companion as app

class Transport(unittest.TestCase):
    def attempt(self,case):
        calls=[]
        state={'tip':'base'}
        if case=='done':state['tip']='local'
        def command(*args):
            if args==('rev-parse','HEAD'):return 'local'
            if args==('rev-parse','local^'):return 'base'
            if 'ls-remote' in args:
                return state['tip']+'\trefs/heads/'+app.BRANCH
            self.assertEqual(args[2:],('push','origin','local:refs/heads/'+app.BRANCH))
            calls.append(args[1])
            if case=='concurrent':
                state['tip']='unrelated'
                raise subprocess.CalledProcessError(1,('git','push'))
            if case=='receipt-lost':
                state['tip']='local'
                raise subprocess.TimeoutExpired(('git','push'),120)
            if case=='down' or (case=='failover' and len(calls)==1):
                raise subprocess.CalledProcessError(1,('git','push'))
            state['tip']='local'
            return ''
        with patch.object(app,'checked_branch'),patch.object(app,'git',side_effect=command):
            if case in ('concurrent','down'):
                self.assertRaises(RuntimeError,app.push_verified,'local','base')
            else:
                app.push_verified('local','base')
                self.assertEqual(state['tip'],'local')
        return calls

    def test_publication(self):
        main=['http.version=HTTP/2']
        both=main+['http.version=HTTP/1.1']
        for case,expected in [('done',[]),('success',main),('failover',both),
                              ('receipt-lost',main),('concurrent',main),('down',both)]:
            with self.subTest(case=case):
                self.assertEqual(self.attempt(case),expected)

if __name__=='__main__':unittest.main()
