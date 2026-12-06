import sys


def error_message_detail(error, error_detail: sys):
    """
    error_detail.exc_info() teen cheezein deta hai:
    (exception type, exception value, traceback object)
    Traceback se hume exact file name aur line number milta hai
    jahan error aaya — normal Python traceback se zyada readable.
    """

    exc_type, exc_val, exc_tb = error_detail.exc_info()

    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_no = exc_tb.tb_lineno
    else:
        file_name = "Unknown"
        line_no = "Unknown"

    error_message = (
        "Error occurred in python script name [{0}] "
        "line number [{1}] error message [{2}]".format(
            file_name, line_no, str(error)
        )
    )

    return error_message


class CustomException(Exception):
    """
    Har jagah raw exception raise karne ki jagah, hum isko
    wrap karte hain. Isse log file mein exact debugging info
    milti hai — bina print/debugger ke bhi pata chal jata hai
    problem kahan hai.
    """

    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(
            error_message, error_detail=error_detail
        )

    def __str__(self):
        return self.error_message
