"""Fast deterministic checks for private turn state. No model download."""
from pathlib import Path
import tempfile
import unittest
import dialogue_rag as dr
import memory_utils as mu

class PrivateTurnTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'owner.json'
        self.mem = mu.load_memory(self.path)

    def push(self, who='a'):
        self.mem['turn_count'] += 1
        n=self.mem['turn_count']
        mu.append_message(self.mem, 'user', f'question {n}', speaker_id=who)
        mu.append_message(self.mem, 'assistant', f'answer {n}')
        dr.archive_completed(self.mem, self.path, who)

    def test_roundtrip_and_limit(self):
        for _ in range(108):
            self.push()
        mu.save_memory(self.mem, self.path)
        data = mu.load_memory(self.path)
        self.assertEqual(len(data['turn_archive']),96)
        self.assertEqual([x['turn'] for x in data['turn_archive']],list(range(10,106)))
        self.assertEqual([x['content'] for x in data['recent_messages'][::2]],
                         ['question 106','question 107','question 108'])

    def test_no_access_other_owner(self):
        for _ in range(5): self.push()
        for path, who in [(self.path,'b'),(self.path,'unknown'),(None,'a'),(self.path.with_name('other.json'),'a')]:
            self.assertEqual(dr.recall(self.mem,path,who,'question',None,None),[])

    def test_no_guest_archive(self):
        for _ in range(6): self.push('unknown')
        self.assertNotIn('turn_archive',self.mem)

    def test_mixed_owner_rejected(self):
        for _ in range(3): self.push()
        self.mem['recent_messages'][0]['speaker_id']='b'
        with self.assertRaises(ValueError):
            self.push('a')
        self.assertFalse(self.mem['turn_archive'])

    def test_prior_quote_not_system_or_current(self):
        live={'role':'user','content':'question'}
        messages=[{'role':'system','content':'public'},live]
        dr.insert_recall(messages,[{'turn':2,'text':'private'}])
        self.assertEqual(messages[-1],live)
        self.assertTrue(all('private' not in x['content'] for x in messages if x['role']=='system'))

if __name__=='__main__': unittest.main()
