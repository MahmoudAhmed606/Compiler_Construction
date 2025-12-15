import string
from format_errors import *

# ---------------------
# CONSTANTS / TOKENS
# ---------------------
DIGITS = '0123456789'
ALPHAs = string.ascii_letters + '_'

# Data types
DSL_INT = 'INT'
DSL_FLOAT = 'FLOAT'
DSL_BOOL = 'BOOL'
DSL_STRING = 'STRING'

# Neural Network specific tokens
DSL_LAYER_TYPE = 'LAYER_TYPE'
DSL_ACTIVATION = 'ACTIVATION'
DSL_OPTIMIZER = 'OPTIMIZER'
DSL_LOSS = 'LOSS'
DSL_METRIC = 'METRIC'

DSL_IDENTIFIER = 'IDENTIFIER'
DSL_KEYWORD = 'KEYWORD'

# Operators and punctuation
DSL_PLUS = 'PLUS'
DSL_MIN = 'MIN'
DSL_MUL = 'MUL'
DSL_DIV = 'DIV'
DSL_EQ = 'EQ'
DSL_ARROW = 'ARROW'
DSL_COLON = 'COLON'
DSL_COMMA = 'COMMA'
DSL_LPAREN = 'LPAREN'
DSL_RPAREN = 'RPAREN'
DSL_LBRACKET = 'LBRACKET'
DSL_RBRACKET = 'RBRACKET'
DSL_LBRACE = 'LBRACE'
DSL_RBRACE = 'RBRACE'

DSL_NEWLINE = 'NEWLINE'
DSL_COMMENT = 'COMMENT'
DSL_WHITESPACE = 'WHITESPACE'
DSL_EOF = 'EOF'

# ---------------------
# Errors / Positions
# ---------------------
class ErrorClass:
    def __init__(self,pos_st,pos_end,type,details=None):
        self.pos_start = pos_st
        self.pos_end = pos_end
        self.type = type
        self.details = details
    def as_string(self):
        error = f'{self.type}:{self.details}'
        error += f' File: {self.pos_start.fname}, ' \
                 f'line: {self.pos_start.line+1}, ' \
                 f'col: {self.pos_start.col+1}'
        error += '\n\n'+highlight_error(self.pos_start.ftext,self.pos_start,self.pos_end)
        return  error

class IllegaleChar(ErrorClass):
    def __init__(self,pos_st,pos_end,details):
        super().__init__(pos_st,pos_end,'Illegal Character',details)
class InvalidSyntaxErr(ErrorClass):
    def __init__(self,pos_st,pos_end,details):
        super().__init__(pos_st,pos_end,'Invalid Syntax', details)

class Position:
    def __init__(self,idx,line,col,fname,ftext):
        self.idx =idx
        self.line = line
        self.col = col
        self.fname = fname
        self.ftext = ftext
    def advance(self,curr_chr=None):
        self.idx +=1
        self.col +=1

        if curr_chr == "\n":
            self.line +=1
            self.col = 0
        return self
    def copy(self):
        return Position(self.idx,self.line,self.col,self.fname,self.ftext)

# ---------------------
# ParseResults / Token
# ---------------------
class ParseResults:
    def __init__(self):
        self.error = None
        self.node = None
    def register(self,res):
        if isinstance(res,ParseResults):
            if res.error: self.error = res.error
            return res.node
        return res
    def success(self,node):
        self.node = node
        return self
    def failure(self,err):
        self.error = err
        return self

class Token:
    def __init__(self,type,value=None,start_pos=None,end_pos=None):
        self.type = type
        self.value = value
        if start_pos:
            self.pos_start = start_pos.copy()
            self.pos_end = start_pos.copy()
            self.pos_end.advance()
        if end_pos:
            self.pos_end = end_pos

    def __repr__(self):
        if self.value is not None: return f'{self.type}:{self.value}'
        else:
            return f'{self.type}'

# ---------------------
# Lexical Analyser (Lexer)
# ---------------------
class LexicalAnalyser:
    def __init__(self,fname,text):
        self.text = text
        self.pos = Position(-1,0,-1,fname,text)
        self.curr_char = None
        self.advance()

    def advance(self):
        self.pos.advance(self.curr_char)
        self.curr_char = self.text[self.pos.idx] if self.pos.idx < len(self.text) else None

    def peek(self):
        nxt = self.pos.idx + 1
        if nxt < len(self.text):
            return self.text[nxt]
        return None

    def make_tokens(self):
        tokens = []
        while self.curr_char is not None:
            # newlines
            if self.curr_char == '\n':
                tokens.append(Token(DSL_NEWLINE, start_pos=self.pos))
                self.advance()
            # whitespace (space or tab) - skip by default
            elif self.curr_char in ' \t\r':
                self.advance()
            # comments start with '#'
            elif self.curr_char == '#':
                tokens.append(self.make_comment())
            # numbers (int / float)
            elif self.curr_char in DIGITS:
                tokens.append(self.make_number())
            # neural network specific keywords and types
            elif self.curr_char.isalpha() or self.curr_char == '_':
                tokens.append(self.make_nn_identifier())
            # strings single or double quoted
            elif self.curr_char == '"' or self.curr_char == "'":
                tok_or_err = self.make_string()
                if isinstance(tok_or_err, Token):
                    tokens.append(tok_or_err)
                else:
                    # return error object style to match existing run() handling
                    return [], tok_or_err
            # arrow '->'
            elif self.curr_char == '-' and self.peek() == '>':
                pos_start = self.pos.copy()
                self.advance()  # '-'
                self.advance()  # '>'
                tokens.append(Token(DSL_ARROW, start_pos=pos_start))
            # single-char operators / punctuation
            elif self.curr_char == '+':
                tokens.append(Token(DSL_PLUS, start_pos=self.pos)); self.advance()
            elif self.curr_char == '-':
                tokens.append(Token(DSL_MIN, start_pos=self.pos)); self.advance()
            elif self.curr_char == '*':
                tokens.append(Token(DSL_MUL, start_pos=self.pos)); self.advance()
            elif self.curr_char == '/':
                tokens.append(Token(DSL_DIV, start_pos=self.pos)); self.advance()
            elif self.curr_char == '(':
                tokens.append(Token(DSL_LPAREN, start_pos=self.pos)); self.advance()
            elif self.curr_char == ')':
                tokens.append(Token(DSL_RPAREN, start_pos=self.pos)); self.advance()
            elif self.curr_char == '[':
                tokens.append(Token(DSL_LBRACKET, start_pos=self.pos)); self.advance()
            elif self.curr_char == ']':
                tokens.append(Token(DSL_RBRACKET, start_pos=self.pos)); self.advance()
            elif self.curr_char == '{':
                tokens.append(Token(DSL_LBRACE, start_pos=self.pos)); self.advance()
            elif self.curr_char == '}':
                tokens.append(Token(DSL_RBRACE, start_pos=self.pos)); self.advance()
            elif self.curr_char == ':':
                tokens.append(Token(DSL_COLON, start_pos=self.pos)); self.advance()
            elif self.curr_char == ',':
                tokens.append(Token(DSL_COMMA, start_pos=self.pos)); self.advance()
            elif self.curr_char == '=':
                tokens.append(Token(DSL_EQ, start_pos=self.pos)); self.advance()
            else:
                pos_st = self.pos.copy()
                ch = self.curr_char
                return [], IllegaleChar(pos_st, self.pos, "'" + ch + "'")
        tokens.append(Token(DSL_EOF, start_pos=self.pos))
        return tokens, None

    # number helper
    def make_number(self):
        num_str = ''
        dot_count = 0
        pos_start = self.pos.copy()

        while self.curr_char is not None and (self.curr_char in DIGITS or self.curr_char == '.'):
            if self.curr_char == '.':
                if dot_count == 1:
                    break
                dot_count += 1
                num_str += '.'
            else:
                num_str += self.curr_char
            self.advance()

        # sanitize forms like ".5" or "5."
        if num_str.startswith('.'):
            num_str = '0' + num_str
        if num_str.endswith('.'):
            num_str = num_str + '0'

        if dot_count == 0:
            return Token(DSL_INT, int(num_str), pos_start, self.pos)
        else:
            return Token(DSL_FLOAT, float(num_str), pos_start, self.pos)

    # neural network specific identifier helper
    def make_nn_identifier(self):
        id_str = ''
        pos_start = self.pos.copy()
        while self.curr_char is not None and (self.curr_char.isalnum() or self.curr_char == '_'):
            id_str += self.curr_char
            self.advance()

        # Neural Network specific keywords
        LAYER_TYPES = {'Dense', 'Conv2D', 'LSTM', 'GRU', 'Dropout', 'BatchNormalization', 'Flatten', 'MaxPooling2D'}
        ACTIVATIONS = {'relu', 'sigmoid', 'tanh', 'softmax', 'linear'}
        OPTIMIZERS = {'adam', 'sgd', 'rmsprop', 'adagrad'}
        LOSSES = {'mse', 'categorical_crossentropy', 'binary_crossentropy', 'sparse_categorical_crossentropy'}
        METRICS = {'accuracy', 'precision', 'recall', 'f1_score'}
        KEYWORDS = {'model', 'input_shape', 'units', 'filters', 'kernel_size', 'rate', 'pool_size', 'epochs', 'batch_size'}

        if id_str in LAYER_TYPES:
            return Token(DSL_LAYER_TYPE, id_str, pos_start, self.pos)
        elif id_str in ACTIVATIONS:
            return Token(DSL_ACTIVATION, id_str, pos_start, self.pos)
        elif id_str in OPTIMIZERS:
            return Token(DSL_OPTIMIZER, id_str, pos_start, self.pos)
        elif id_str in LOSSES:
            return Token(DSL_LOSS, id_str, pos_start, self.pos)
        elif id_str in METRICS:
            return Token(DSL_METRIC, id_str, pos_start, self.pos)
        elif id_str in KEYWORDS:
            return Token(DSL_KEYWORD, id_str, pos_start, self.pos)
        elif id_str in ('true','false'):
            return Token(DSL_BOOL, True if id_str == 'true' else False, pos_start, self.pos)
        else:
            return Token(DSL_IDENTIFIER, id_str, pos_start, self.pos)

    # string helper (supports escapes like \n, \t, \\)
    def make_string(self):
        quote_char = self.curr_char
        pos_start = self.pos.copy()
        self.advance()  # skip opening quote
        string_val = ''
        escape = False

        while self.curr_char is not None and (self.curr_char != quote_char or escape):
            if escape:
                if self.curr_char == 'n':
                    string_val += '\n'
                elif self.curr_char == 't':
                    string_val += '\t'
                else:
                    string_val += self.curr_char
                escape = False
            else:
                if self.curr_char == '\\':
                    escape = True
                else:
                    string_val += self.curr_char
            self.advance()

        if self.curr_char != quote_char:
            # unterminated string -> return an error to match file's run() behavior
            return IllegaleChar(pos_start, self.pos, "Unterminated string")
        self.advance()  # skip closing quote
        return Token(DSL_STRING, string_val, pos_start, self.pos)

    # comment helper (reads until end of line)
    def make_comment(self):
        comment_str = ''
        pos_start = self.pos.copy()
        # skip starting '#'
        self.advance()
        while self.curr_char is not None and self.curr_char != '\n':
            comment_str += self.curr_char
            self.advance()
        return Token(DSL_COMMENT, comment_str.strip(), pos_start, self.pos)

# ---------------------
# AST node classes for Neural Network DSL
# ---------------------
class LayerNode:
    def __init__(self, layer_type, parameters):
        self.layer_type = layer_type
        self.parameters = parameters
    def __repr__(self):
        params_str = ', '.join([f'{k}={v}' for k, v in self.parameters.items()])
        return f'{self.layer_type}({params_str})'

class ModelNode:
    def __init__(self, layers, compile_config):
        self.layers = layers
        self.compile_config = compile_config
    def __repr__(self):
        layers_str = ' -> '.join([str(layer) for layer in self.layers])
        compile_str = f"compile(optimizer='{self.compile_config['optimizer']}', loss='{self.compile_config['loss']}', metrics={self.compile_config['metrics']})"
        return f'Model({layers_str})\n{compile_str}'
"""

model       ::= layer ( '->' layer )* ( NEWLINE? compile_call )?
layer       ::= IDENT '(' params? ')'
params      ::= param ( ',' param )*
param       ::= IDENT '=' value
value       ::= INT | STRING | IDENT | list_literal
list_literal::= '[' ( value (',' value)* )? ']'
compile_call::= 'compile' '(' params? ')'

"""
# ---------------------
# Parser for Neural Network DSL
# ---------------------
# ---------------------
# Parser for Neural Network DSL (updated)
# ---------------------
class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.tok_idx = -1
        self.advance()

    def advance(self):
        self.tok_idx += 1
        if self.tok_idx < len(self.tokens):
            self.current_tok = self.tokens[self.tok_idx]
        return self.current_tok

    def parse(self):
        res = self.model()
        if not res.error and self.current_tok.type != DSL_EOF:
            return res.failure(InvalidSyntaxErr(
                self.current_tok.pos_start, self.current_tok.pos_end, "Unexpected token"
            ))
        return res

    # ---------------------
    # top-level model rule
    # model ::= layer ( '->' layer )* ( NEWLINE* compile_call )?
    # ---------------------
    def model(self):
        res = ParseResults()
        layers = []

        # parse 0 or more layers connected by arrows
        while self.current_tok.type == DSL_LAYER_TYPE:
            layer_res = self.layer()
            if layer_res.error:
                return layer_res
            layers.append(layer_res.node)

            # after a layer: either arrow -> next layer, or newline/EOF/compile
            if self.current_tok.type == DSL_ARROW:
                self.advance()  # consume '->' and continue
                continue
            elif self.current_tok.type in (DSL_NEWLINE, DSL_EOF):
                break
            elif self.current_tok.type == DSL_LAYER_TYPE:
                # implicit error (missing arrow)
                return res.failure(InvalidSyntaxErr(
                    self.current_tok.pos_start, self.current_tok.pos_end,
                    "Expected '->' between layers"
                ))
            else:
                break

        # skip optional newlines
        while self.current_tok.type == DSL_NEWLINE:
            self.advance()

        # optional compile(...) call
        compile_cfg_res = self.compile_config()
        if compile_cfg_res.error:
            return compile_cfg_res

        return res.success(ModelNode(layers, compile_cfg_res.node))

    # ---------------------
    # layer rule
    # layer ::= LAYER_TYPE '(' params? ')'
    # ---------------------
    def layer(self):
        res = ParseResults()
        pos_start = self.current_tok.pos_start

        if self.current_tok.type != DSL_LAYER_TYPE:
            return res.failure(InvalidSyntaxErr(
                pos_start, self.current_tok.pos_end, "Expected layer type"
            ))
        layer_type = self.current_tok.value
        self.advance()

        if self.current_tok.type != DSL_LPAREN:
            return res.failure(InvalidSyntaxErr(
                pos_start, self.current_tok.pos_end, "Expected '(' after layer type"
            ))
        self.advance()  # consume '('

        parameters = {}
        # empty params: ()
        if self.current_tok.type == DSL_RPAREN:
            self.advance()
            return res.success(LayerNode(layer_type, parameters))

        # parse params
        while self.current_tok.type != DSL_RPAREN:
            # param name
            if self.current_tok.type not in (DSL_KEYWORD, DSL_IDENTIFIER):
                return res.failure(InvalidSyntaxErr(
                    self.current_tok.pos_start, self.current_tok.pos_end,
                    "Expected parameter name"
                ))
            param_name = self.current_tok.value
            self.advance()

            if self.current_tok.type != DSL_EQ:
                return res.failure(InvalidSyntaxErr(
                    self.current_tok.pos_start, self.current_tok.pos_end,
                    "Expected '=' after parameter name"
                ))
            self.advance()  # consume '='

            # param value (use helper)
            val_res = self.parse_value()
            if val_res.error:
                return val_res
            param_value = val_res.node
            parameters[param_name] = param_value

            # after value: comma or closing paren
            if self.current_tok.type == DSL_COMMA:
                self.advance()
                continue
            elif self.current_tok.type == DSL_RPAREN:
                break
            else:
                return res.failure(InvalidSyntaxErr(
                    self.current_tok.pos_start, self.current_tok.pos_end,
                    "Expected ',' or ')' after parameter"
                ))

        # expect ')'
        if self.current_tok.type != DSL_RPAREN:
            return res.failure(InvalidSyntaxErr(
                self.current_tok.pos_start, self.current_tok.pos_end, "Expected ')'"
            ))
        self.advance()  # consume ')'
        return res.success(LayerNode(layer_type, parameters))

    # ---------------------
    # value parsing helpers
    # value ::= INT | FLOAT | STRING | BOOL | ACTIVATION | IDENTIFIER | list_literal
    # list_literal ::= '[' ( value (',' value)* )? ']'
    # ---------------------
    def parse_value(self):
        res = ParseResults()

        if self.current_tok.type in (DSL_INT, DSL_FLOAT, DSL_STRING, DSL_BOOL, DSL_ACTIVATION):
            val = self.current_tok.value
            self.advance()
            return res.success(val)

        if self.current_tok.type == DSL_IDENTIFIER:
            # identifiers can be used as values (e.g., 'relu' if not tokenized as ACTIVATION)
            val = self.current_tok.value
            self.advance()
            return res.success(val)

        if self.current_tok.type == DSL_LBRACKET:
            return self.parse_list_literal()

        return res.failure(InvalidSyntaxErr(
            self.current_tok.pos_start, self.current_tok.pos_end,
            "Expected parameter value"
        ))

    def parse_list_literal(self):
        res = ParseResults()
        elements = []

        # consume '['
        if self.current_tok.type != DSL_LBRACKET:
            return res.failure(InvalidSyntaxErr(
                self.current_tok.pos_start, self.current_tok.pos_end,
                "Expected '[' to start list"
            ))
        self.advance()

        # empty list []
        if self.current_tok.type == DSL_RBRACKET:
            self.advance()
            return res.success(elements)

        # parse elements
        while True:
            val_res = self.parse_value()
            if val_res.error:
                return val_res
            elements.append(val_res.node)

            if self.current_tok.type == DSL_COMMA:
                self.advance()
                continue
            elif self.current_tok.type == DSL_RBRACKET:
                self.advance()
                break
            else:
                return res.failure(InvalidSyntaxErr(
                    self.current_tok.pos_start, self.current_tok.pos_end,
                    "Expected ',' or ']' in list literal"
                ))

        return res.success(elements)

    # ---------------------
    # compile(...) parsing (optional)
    # compile_call ::= 'compile' '(' params? ')'
    # ---------------------
    def compile_config(self):
        res = ParseResults()
        # defaults
        compile_cfg = {'optimizer': 'adam', 'loss': 'categorical_crossentropy', 'metrics': ['accuracy']}

        # check for optional compile identifier (must be IDENTIFIER token 'compile')
        if self.current_tok.type == DSL_IDENTIFIER and self.current_tok.value == 'compile':
            self.advance()
            if self.current_tok.type != DSL_LPAREN:
                return res.failure(InvalidSyntaxErr(self.current_tok.pos_start, self.current_tok.pos_end, "Expected '(' after compile"))
            self.advance()  # consume '('

            # empty compile()
            if self.current_tok.type == DSL_RPAREN:
                self.advance()
                return res.success(compile_cfg)

            # parse compile params
            while self.current_tok.type != DSL_RPAREN:
                if self.current_tok.type not in (DSL_IDENTIFIER, DSL_KEYWORD):
                    return res.failure(InvalidSyntaxErr(self.current_tok.pos_start, self.current_tok.pos_end, "Expected compile parameter name"))
                name = self.current_tok.value
                self.advance()

                if self.current_tok.type != DSL_EQ:
                    return res.failure(InvalidSyntaxErr(self.current_tok.pos_start, self.current_tok.pos_end, "Expected '=' in compile parameter"))
                self.advance()

                val_res = self.parse_value()
                if val_res.error:
                    return val_res
                compile_cfg[name] = val_res.node

                if self.current_tok.type == DSL_COMMA:
                    self.advance()
                    continue
                elif self.current_tok.type == DSL_RPAREN:
                    break
                else:
                    return res.failure(InvalidSyntaxErr(self.current_tok.pos_start, self.current_tok.pos_end, "Expected ',' or ')' in compile call"))

            # consume ')'
            if self.current_tok.type != DSL_RPAREN:
                return res.failure(InvalidSyntaxErr(self.current_tok.pos_start, self.current_tok.pos_end, "Expected ')' to close compile"))
            self.advance()
            return res.success(compile_cfg)

        return res.success(compile_cfg)
        
def run(fn,text):
    lexer = LexicalAnalyser(fn,text)
    tokens,errors = lexer.make_tokens()
    if errors: return None,errors
    # AST
    parser = Parser(tokens)
    ast = parser.parse()

    return ast.node,ast.error