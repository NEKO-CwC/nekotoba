"""给用户看的错误：说清楚怎么了、接下来怎么办。CLI 把它打印出来，MCP 把它作为工具错误交给 agent。"""


class UserError(Exception):
    pass
