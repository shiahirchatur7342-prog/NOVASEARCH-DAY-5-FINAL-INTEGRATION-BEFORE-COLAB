import socket
import unittest
from unittest.mock import patch

from url_validator import is_safe_url


class URLValidationTests(unittest.TestCase):

    @patch("url_validator.socket.getaddrinfo")
    def test_accepts_valid_https_url(self, mock_dns):
        mock_dns.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "",
             ("93.184.216.34", 443))
        ]

        self.assertTrue(is_safe_url("https://example.com"))

    @patch("url_validator.socket.getaddrinfo")
    def test_accepts_valid_http_url(self, mock_dns):
        mock_dns.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "",
             ("93.184.216.34", 80))
        ]

        self.assertTrue(is_safe_url("http://example.com"))

    def test_rejects_ftp_url(self):
        self.assertFalse(is_safe_url("ftp://example.com"))

    def test_rejects_missing_hostname(self):
        self.assertFalse(is_safe_url("https:///"))

    def test_rejects_username_password(self):
        self.assertFalse(
            is_safe_url("https://user:pass@example.com")
        )

    def test_rejects_invalid_port(self):
        self.assertFalse(
            is_safe_url("https://example.com:invalid")
        )

    @patch("url_validator.socket.getaddrinfo")
    def test_rejects_private_ip(self, mock_dns):
        mock_dns.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "",
             ("192.168.1.1", 443))
        ]

        self.assertFalse(is_safe_url("https://example.com"))

    @patch("url_validator.socket.getaddrinfo")
    def test_rejects_loopback_ip(self, mock_dns):
        mock_dns.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "",
             ("127.0.0.1", 443))
        ]

        self.assertFalse(is_safe_url("https://example.com"))

    @patch("url_validator.socket.getaddrinfo")
    def test_rejects_mixed_public_and_private_ips(self, mock_dns):
        mock_dns.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "",
             ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "",
             ("192.168.1.1", 443))
        ]

        self.assertFalse(is_safe_url("https://example.com"))

    @patch("url_validator.socket.getaddrinfo",
           side_effect=socket.gaierror)
    def test_rejects_dns_failure(self, mock_dns):
        self.assertFalse(is_safe_url("https://example.com"))

    def test_rejects_empty_url(self):
        self.assertFalse(is_safe_url(""))

    def test_rejects_non_string_url(self):
        self.assertFalse(is_safe_url(None))


if __name__ == "__main__":
    unittest.main()
