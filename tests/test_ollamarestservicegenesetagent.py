#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `OllamaRestServiceGenesetAgent`"""

import unittest
from unittest.mock import patch, MagicMock

import requests

from cellmaps_hierarchyeval.analysis import OllamaRestServiceGenesetAgent
from cellmaps_hierarchyeval.exceptions import CellmapshierarchyevalError

LLM_OUTPUT = 'Process: someproc\nConfidence Score: 0.50\nsome output'


def get_response(status_code):
    """
    Creates fake response from service
    """
    response = MagicMock()
    response.status_code = status_code
    response.text = 'some text'
    response.json.return_value = {'response': LLM_OUTPUT}
    return response


@patch('cellmaps_hierarchyeval.analysis.time.sleep')
@patch('cellmaps_hierarchyeval.analysis.requests.post')
class TestOllamaRestServiceGenesetAgent(unittest.TestCase):

    def get_agent(self):
        return OllamaRestServiceGenesetAgent(rest_url='http://foo/api/generate',
                                             max_retries=3, retry_wait=10)

    def test_annotate_gene_set_success(self, mock_post, mock_sleep):
        mock_post.return_value = get_response(200)
        res = self.get_agent().annotate_gene_set(['gene1', 'gene2'])
        self.assertEqual(('someproc', '0.50', LLM_OUTPUT), res)
        self.assertEqual(1, mock_post.call_count)
        mock_sleep.assert_not_called()

    def test_annotate_gene_set_success_after_retries(self, mock_post, mock_sleep):
        for failure in [get_response(503),
                        requests.exceptions.ConnectionError('refused'),
                        requests.exceptions.ReadTimeout('timed out')]:
            mock_post.reset_mock()
            mock_sleep.reset_mock()
            mock_post.side_effect = [failure, failure, get_response(200)]
            res = self.get_agent().annotate_gene_set(['gene1', 'gene2'])
            self.assertEqual('someproc', res[0])
            self.assertEqual(3, mock_post.call_count)
            self.assertEqual([10, 20], [c.args[0] for c in mock_sleep.call_args_list])

    def test_annotate_gene_set_max_retries_exceeded(self, mock_post, mock_sleep):
        for failure, expected in [(get_response(503), '503'),
                                  (requests.exceptions.ReadTimeout('timed out'), 'timed out')]:
            mock_post.reset_mock()
            mock_post.side_effect = [failure, failure, failure]
            with self.assertRaises(CellmapshierarchyevalError) as ce:
                self.get_agent().annotate_gene_set(['gene1', 'gene2'])
            self.assertTrue('Max retries exceeded' in str(ce.exception))
            self.assertTrue(expected in str(ce.exception))
            self.assertEqual(3, mock_post.call_count)

    def test_annotate_gene_set_no_retry_on_client_error(self, mock_post, mock_sleep):
        mock_post.return_value = get_response(404)
        with self.assertRaises(CellmapshierarchyevalError) as ce:
            self.get_agent().annotate_gene_set(['gene1', 'gene2'])
        self.assertTrue('404' in str(ce.exception))
        self.assertEqual(1, mock_post.call_count)


if __name__ == '__main__':
    unittest.main()
